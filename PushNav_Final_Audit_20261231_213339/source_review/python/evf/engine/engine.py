# Copyright (C) 2026 Arun Venkataswamy
#
# This file is part of PushNav.
#
# PushNav is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# PushNav is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with PushNav. If not, see <https://www.gnu.org/licenses/>.

"""Engine coordinator ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â wires all components together.

Per SPEC_ARCHITECTURE.md and impl0.md Ãƒâ€šÃ‚Â§Phase 8.
Central coordinator that owns the lifecycle of every subsystem.
"""

import io
import json
import logging
import os
import re
import threading
import tempfile
from dataclasses import dataclass
import time
from pathlib import Path

from evf.camera.subprocess_mgr import SubprocessManager
from evf.config.logging_setup import setup_logging
from evf.config.manager import ConfigManager
from evf.engine.audio import AudioAlert
from evf.engine.frame_buffer import LatestFrame
from evf.engine.goto_target import GotoTarget
from evf.engine.pointing import PointingSnapshot, PointingState
from evf.engine.sample_injector import SampleInjector
from evf.engine.state import EngineState, StateMachine
from evf.engine.status_led import StatusLedController, find_leds
from evf.solver.solver import PlateSolver
import numpy as np

from evf.solver.sync import (
    SyncCandidate,
    auto_select,
    build_sync_candidates,
    compute_body_frame_sync,
    orientation_from_radec_roll,
)
from evf.network import local_ip
from evf.paths import version_json
from evf.solver.thread import SolverThread
from evf.lx200.server import Lx200Server
from evf.stellarium.server import StellariumServer
from evf.webserver.server import WebServer
from evf.imu.service import ImuService
from evf.imu.iphone_motion import IPhoneMotionService
from evf.imu.sensorlog_udp import SensorLogUDPReceiver
from evf.imu.alignment_workflow import ImuAlignmentWorkflow
from evf.imu.alignment_calibration import camera_from_telescope_from_pairs

logger = logging.getLogger(__name__)

_VERSION_PATH = version_json()


def _read_app_version() -> str:
    """Read app_version string from VERSION.json at engine init.

    Falls back to '0.0.0' if the file is missing or malformed so that the
    LX200 :GVN# reply always returns a well-formed 'PushNav <version>#'.
    """
    try:
        with open(_VERSION_PATH) as f:
            data = json.load(f)
        return str(data.get("app_version", "0.0.0"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return "0.0.0"


_V4L2_SYSFS = Path("/sys/class/video4linux")
# A USB camera's sysfs device path runs through a root hub (".../usb3/3-2/...");
# SoC video blocks (Pi ISP, HEVC decoder) sit under /platform/ with no /usbN/.
_USB_DEVICE_PATH = re.compile(r"/usb\d+/")


def _usb_video_device_present() -> bool:
    """True if any USB video device is attached (Linux sysfs).

    Lets the headless camera watchdog skip spawning camera_server ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â and
    logging its failure ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â every few seconds while nothing is plugged in.
    Returns True when sysfs is unavailable, so the caller just tries.
    """
    if not _V4L2_SYSFS.is_dir():
        return True
    for node in _V4L2_SYSFS.iterdir():
        try:
            if _USB_DEVICE_PATH.search(str((node / "device").resolve())):
                return True
        except OSError:
            continue
    return False


@dataclass(frozen=True)
class PlateSolveAnchor:
    """A successful celestial solution paired with one IMU orientation."""
    ra_j2000: float
    dec_j2000: float
    roll: float
    pointing_timestamp: float
    frame_timestamp: float
    frame_id: int
    quaternion: tuple[float, float, float, float]
    imu_device_time_us: int
    telescope_to_sky: tuple[tuple[float, float, float], ...]
    camera_boresight_telescope: tuple[float, float, float] = (1.0, 0.0, 0.0)
    continuity_id: int = 0


class Engine:
    """Central coordinator that owns all components and manages their lifecycle.

    Startup creates shared data structures (LatestFrame, PointingState,
    StateMachine, ConfigManager) and launches subsystems (camera subprocess,
    Stellarium server, solver).  The UI reads from these structures and
    calls back into the engine for tracking toggle and camera control changes.
    """

    def __init__(
        self,
        *,
        dev_mode: bool = False,
        config: ConfigManager | None = None,
    ) -> None:
        # Shared data structures
        self._frame_buffer = LatestFrame()
        self._pointing_state = PointingState()
        self._state_machine = StateMachine()
        self._config = config if config is not None else ConfigManager()
        self._goto_target = GotoTarget()
        self._app_version = _read_app_version()
        self._dev_mode = dev_mode

        # Sample injector (continuous JPEG injection for dev/debug)
        self._sample_injector = SampleInjector(self._frame_buffer)

        # Components (created during startup)
        self._solver: PlateSolver | None = None
        self._solver_thread: SolverThread | None = None
        self._audio: AudioAlert | None = None
        self._subprocess_mgr: SubprocessManager | None = None
        # Serializes camera (re)starts: the UI "Retry camera" button, the
        # headless watchdog and shutdown must never race each other.
        self._camera_lock = threading.Lock()
        self._camera_watchdog: threading.Thread | None = None
        self._status_led: StatusLedController | None = None
        # Set once shutdown() begins; stops the watchdog and refuses retries.
        self._shutting_down = threading.Event()
        # "Waiting for camera" is logged once per absence, not every attempt.
        self._camera_wait_logged = False
        self._stellarium: StellariumServer | None = None
        self._lx200: Lx200Server | None = None
        self._webserver: WebServer | None = None
        self._imu_service: ImuService | IPhoneMotionService | None = None
        self._iphone_motion_service: IPhoneMotionService | None = None
        self._sensorlog_udp_receiver: SensorLogUDPReceiver | None = None
        self._iphone_alignment_continuity_id: int | None = None
        self._imu_alignment_workflow: ImuAlignmentWorkflow | None = None
        self._imu_camera_capture_active = False
        self._imu_camera_from_telescope: np.ndarray | None = None
        self._plate_solve_anchor_lock = threading.Lock()
        self._plate_solve_anchor: PlateSolveAnchor | None = None
        self._iphone_alignment_fit_lock = threading.Lock()
        self._imu_tracking_stop = threading.Event()
        self._imu_tracking_thread: threading.Thread | None = None

        # Sync state (two-phase calibration)
        self._sync_lock = threading.Lock()
        self._sync_error: str | None = None
        self._sync_candidates: list[SyncCandidate] | None = None
        self._sync_selected_idx: int | None = None
        self._sync_camera_ra: float = 0.0
        self._sync_camera_dec: float = 0.0
        self._sync_camera_roll: float = 0.0

    # -- properties -----------------------------------------------------------

    @property
    def frame_buffer(self) -> LatestFrame:
        return self._frame_buffer

    @property
    def pointing_state(self) -> PointingState:
        return self._pointing_state

    @property
    def state_machine(self) -> StateMachine:
        return self._state_machine

    @property
    def config(self) -> ConfigManager:
        return self._config

    @property
    def app_version(self) -> str:
        return self._app_version

    @property
    def dev_mode(self) -> bool:
        return self._dev_mode

    @property
    def sample_injector(self) -> SampleInjector:
        return self._sample_injector

    @property
    def imu_attitude(self):
        """Latest read-only relative IMU attitude, if available."""
        if self._imu_service is None:
            return None
        return self._imu_service.latest_attitude

    @property
    def imu_snapshot(self):
        """Latest synchronized IMU snapshot, if available."""
        if self._imu_service is None:
            return None
        return self._imu_service.latest_snapshot

    @property
    def plate_solve_anchor(self) -> PlateSolveAnchor | None:
        """Latest valid plate-solve/IMU anchor, if one was captured."""
        with self._plate_solve_anchor_lock:
            return self._plate_solve_anchor

    @property
    def camera_connected(self) -> bool:
        """True if the camera subprocess is running and connected."""
        return self._subprocess_mgr is not None and self._subprocess_mgr.running

    @property
    def camera_controls(self) -> list[dict] | None:
        """Return the current camera controls, or None if not connected."""
        if self._subprocess_mgr and self._subprocess_mgr.client:
            return self._subprocess_mgr.client.controls
        return None

    @property
    def consecutive_failures(self) -> int:
        if self._solver_thread:
            return self._solver_thread.consecutive_failures
        return 0

    @property
    def audio_enabled(self) -> bool:
        return self._config.audio_enabled

    @audio_enabled.setter
    def audio_enabled(self, value: bool) -> None:
        self._config.audio_enabled = value
        if self._audio:
            self._audio.enabled = value

    @property
    def goto_target(self) -> GotoTarget:
        return self._goto_target

    def clear_goto_target(self) -> None:
        self._goto_target.clear()

    def set_goto_target(self, ra_deg: float, dec_deg: float) -> None:
        """Set the GOTO target. Used by the catalog 'Set as target' flow."""
        self._goto_target.set(float(ra_deg), float(dec_deg))

    def set_audio_enabled(self, enabled: bool) -> None:
        self.audio_enabled = enabled

    def set_lx200_epoch(self, epoch: str) -> None:
        """Set the LX200 reported coordinate epoch ('jnow' or 'j2000').

        'jnow' is the LX200 standard (SkySafari / INDI / ASCOM / real Meade);
        'j2000' is for Stellarium Mobile PLUS, which reads LX200 coords as J2000.
        Persists to config and applies to the running server immediately.
        """
        epoch = epoch.lower()
        if epoch not in ("jnow", "j2000"):
            raise ValueError(f"lx200_epoch must be 'jnow' or 'j2000', got {epoch!r}")
        self._config.lx200_epoch = epoch
        if self._lx200 is not None:
            self._lx200.set_report_j2000(epoch == "j2000")

    @property
    def location(self) -> dict:
        """Resolve the active observer location.

        Priority:
          1. Stellarium status 'location' field, when a Stellarium client is
             actively reporting one (source='stellarium').
          2. ConfigManager.location, when manually set (source='manual').
          3. None ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â neither available (source=None, lat/lon both None).
        """
        if self._stellarium is not None:
            status = self._stellarium.stellarium_status
            if status:
                loc = status.get("location") if isinstance(status, dict) else None
                if loc and loc.get("latitude") is not None and loc.get("longitude") is not None:
                    return {
                        "latitude": float(loc["latitude"]),
                        "longitude": float(loc["longitude"]),
                        "source": "stellarium",
                    }
        manual = self._config.location
        if manual is not None:
            return {
                "latitude": manual[0],
                "longitude": manual[1],
                "source": "manual",
            }
        return {"latitude": None, "longitude": None, "source": None}

    def set_location(self, latitude: float | None, longitude: float | None) -> None:
        """Persist a manual location. Pass (None, None) to clear."""
        if latitude is None or longitude is None:
            self._config.location = None
        else:
            self._config.location = (float(latitude), float(longitude))

    def inject_sample(self, name: str | None) -> None:
        """Start/stop continuous injection of a sample image (dev only).

        name: one of {"a","b","c","d","orion"} or None to stop.
        """
        from evf.paths import samples_dir
        from evf.engine.sample_injector import load_sample_jpeg

        if not self._dev_mode:
            logger.warning("inject_sample called outside dev_mode ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ignoring")
            return
        if name is None:
            self._sample_injector.set_jpeg(None, None)
            self._frame_buffer.clear()
            logger.info("Sample injection stopped")
            return
        sd = samples_dir()
        if sd is None:
            logger.error("Samples directory not available in this build")
            return
        try:
            jpeg = load_sample_jpeg(sd, name)
            self._sample_injector.set_jpeg(jpeg, name)
            logger.info("Sample injection started: %s.png", name)
        except Exception as exc:
            logger.error("Failed to load sample %s: %s", name, exc)

    def inject_target(self, ra_deg: float, dec_deg: float) -> None:
        """Set the GOTO target manually (dev only)."""
        if not self._dev_mode:
            logger.warning("inject_target called outside dev_mode ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ignoring")
            return
        self._goto_target.set(ra_deg, dec_deg)
        logger.info("Dev: injected GOTO target at RA %.4fÃƒâ€šÃ‚Â° Dec %.4fÃƒâ€šÃ‚Â°", ra_deg, dec_deg)

    def capture_frame(self) -> Path | None:
        """Save the latest frame to ~/Downloads as PNG. Returns the path or None."""
        from datetime import datetime
        from PIL import Image

        jpeg, _ts, _fid = self._frame_buffer.get()
        if jpeg is None:
            return None
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = Path.home() / "Downloads" / f"evf_capture_{timestamp}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest)
        logger.info("Frame captured: %s", dest)
        return dest

    def set_min_matches(self, value: int) -> None:
        self._config.min_matches = int(value)

    def set_max_prob(self, value: float) -> None:
        self._config.max_prob = float(value)

    @property
    def stellarium_status(self) -> dict | None:
        if self._stellarium:
            return self._stellarium.stellarium_status
        return None

    @property
    def stellarium_object(self) -> dict | None:
        if self._stellarium:
            return self._stellarium.stellarium_object
        return None

    @property
    def stellarium_address(self) -> str | None:
        """Address to paste into desktop Stellarium's Telescope Control plugin.

        On a Raspberry Pi appliance the server binds 0.0.0.0, so advertise the
        LAN IP for desktop Stellarium running on another machine. On Mac /
        Windows / x86 Linux dev boxes the server binds 127.0.0.1 (same-machine
        use), so advertise "localhost". Falls back to "localhost" if the
        server is bound to 0.0.0.0 but no LAN IP is available.
        """
        if self._stellarium is None:
            return None
        port = self._stellarium.port
        if self._stellarium.host == "0.0.0.0":
            ip = local_ip()
            if ip is not None:
                return f"{ip}:{port}"
        return f"localhost:{port}"

    @property
    def lx200_address(self) -> str | None:
        """Address to paste into SkySafari / Stellarium Mobile / INDI / ASCOM.

        LX200 server binds 0.0.0.0 so we advertise the LAN IP (same IP the
        mobile web URL uses) so mobile apps on the same network can connect.

        Returns None when the LX200 server isn't running OR no LAN is
        available ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the UI distinguishes these via the lx200_running flag.
        """
        if self._lx200 is None:
            return None
        ip = local_ip()
        if ip is None:
            return None
        return f"{ip}:{self._lx200.port}"

    @property
    def lx200_running(self) -> bool:
        """True if the LX200 server bound its socket successfully."""
        return self._lx200 is not None

    @property
    def stellarium_has_client(self) -> bool:
        """True if the Stellarium server currently has any client connected.

        Stellarium holds a persistent TCP connection, so this is a simple
        boolean ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the UI lights the Stellarium activity indicator while it
        is True.
        """
        return self._stellarium is not None and self._stellarium.client_count > 0

    # LX200 clients (notably SkySafari in polling mode) open a fresh TCP
    # connection per command, so "has client connected right now" is almost
    # never True. Instead we expose the time since the last connect or
    # received command and hold the indicator lit for _LX200_INDICATOR_HOLD
    # seconds. The user asked for a minimum hold of 100 ms.
    _LX200_INDICATOR_HOLD = 0.1  # seconds

    @property
    def lx200_active(self) -> bool:
        """True if the LX200 server saw a connect or a command within the
        last _LX200_INDICATOR_HOLD seconds."""
        if self._lx200 is None:
            return False
        last = self._lx200.last_activity_monotonic
        if last == 0.0:
            return False
        return (time.monotonic() - last) < self._LX200_INDICATOR_HOLD

    # -- startup (Ãƒâ€šÃ‚Â§8.2) -------------------------------------------------------

    def startup_logging(self) -> None:
        """Initialize logging and log version info."""
        setup_logging(verbose=self._config.verbose, console=True)
        logger.info("EVF starting up")
        self._log_version()

    @staticmethod
    def _load_imu_camera_alignment(imu_dir: Path) -> np.ndarray | None:
        """Load a verified telescope-body to camera-body rotation.

        sensor_alignment.json must contain both:
          mapping_status: "VERIFIED"
          camera_from_telescope_status: "VERIFIED"
          camera_from_telescope: proper 3x3 rotation matrix

        The matrix maps telescope-body vectors into camera-body coordinates.
        """
        alignment_path = Path(imu_dir) / "sensor_alignment.json"
        try:
            with alignment_path.open("r", encoding="utf-8-sig") as stream:
                alignment = json.load(stream)

            if alignment.get("mapping_status") != "VERIFIED":
                raise ValueError("IMU sensor-to-telescope mapping is not VERIFIED")
            if alignment.get("camera_from_telescope_status") != "VERIFIED":
                raise ValueError("camera_from_telescope calibration is not VERIFIED")

            matrix = np.asarray(alignment["camera_from_telescope"], dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError("camera_from_telescope must be a finite 3x3 matrix")
            if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3):
                raise ValueError("camera_from_telescope rows/columns are not orthonormal")
            if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-3):
                raise ValueError("camera_from_telescope must have determinant +1")
            return matrix
        except FileNotFoundError:
            logger.warning(
                "IMU pointing propagation disabled: %s is missing",
                alignment_path,
            )
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            logger.warning("IMU pointing propagation disabled: %s", exc)
        return None

    def startup_imu(self) -> None:
        """Start the configured phone or serial IMU source."""
        imu_dir = self._config.path.parent / "imu"
        source = str(self._config.get("imu", "source") or "iphone").lower()
        if source in ("iphone", "sensorlog"):
            # The camera->telescope transform is independent of the phone.
            self._imu_camera_from_telescope = self._load_imu_camera_alignment(imu_dir)
            phone = IPhoneMotionService(imu_dir)
            phone.start()

            self._iphone_motion_service = phone
            self._imu_service = phone
            self._imu_alignment_workflow = ImuAlignmentWorkflow(phone)
            self._load_iphone_alignment(imu_dir, phone, self._imu_camera_from_telescope)
            # Collect camera/phone pairs automatically; the user does not run
            # the old four-direction serial-IMU sweep workflow.
            self._imu_camera_capture_active = not phone.sensor_mapping_verified
            if source == "sensorlog":
                port = int(self._config.get("imu", "sensorlog_udp_port") or 8766)
                receiver = SensorLogUDPReceiver(phone, host="0.0.0.0", port=port)
                if receiver.start():
                    self._sensorlog_udp_receiver = receiver
                else:
                    logger.error(
                        "SensorLog UDP input is unavailable on port %d: %s",
                        port, receiver.status().get("error"),
                    )
            if self._imu_camera_from_telescope is None:
                logger.warning(
                    "iPhone motion is receiving, but the existing verified "
                    "camera-to-telescope transform is unavailable; pointing "
                    "propagation remains disabled."
                )
        elif source == "arduino":
            self._iphone_motion_service = None
            self._imu_camera_from_telescope = self._load_imu_camera_alignment(imu_dir)
            self._imu_service = ImuService(imu_dir, port=self._config.imu_port)
            self._imu_service.start()
            self._imu_alignment_workflow = ImuAlignmentWorkflow(self._imu_service)
            self._imu_camera_capture_active = False
        else:
            raise ValueError(f"Unsupported IMU source: {source!r}")

        self._imu_tracking_stop.clear()
        self._imu_tracking_thread = threading.Thread(
            target=self._propagate_imu_pointing,
            name="imu-pointing",
            daemon=True,
        )
        self._imu_tracking_thread.start()

    @staticmethod
    def _load_iphone_alignment(
        imu_dir: Path,
        service: IPhoneMotionService,
        camera_from_telescope=None,
    ) -> None:
        path = Path(imu_dir) / "iphone_alignment.json"
        try:
            raw = path.read_text(encoding="utf-8-sig").strip()
            # Repair the historical file ending containing literal backslash-n
            # characters after the JSON object. Do not alter JSON string values.
            if raw.endswith("\\n"):
                raw = raw[:-2].rstrip()
            data = json.loads(raw)
            saved_camera = np.asarray(data["camera_from_telescope"], dtype=float)
            if (
                camera_from_telescope is None
                or saved_camera.shape != (3, 3)
                or not np.allclose(saved_camera, camera_from_telescope, atol=1e-4)
            ):
                raise ValueError("camera-to-telescope calibration changed; re-align iPhone")
            service.set_orientation_transform(
                data["phone_from_telescope"],
                conjugate=bool(data.get("quaternion_conjugate", False)),
            )
            logger.info(
                "Loaded verified iPhone-to-telescope transform from %s", path
            )
        except FileNotFoundError:
            logger.info(
                "iPhone alignment not yet saved; automatic plate-solve pairing is enabled."
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Saved iPhone alignment is invalid; recalibration required: %s", exc)


    def startup_solver(self) -> None:
        """Load tetra3rs database (~1s)."""
        try:
            self._solver = PlateSolver()
        except Exception as exc:
            logger.error("Failed to load tetra3rs database: %s", exc)

    def startup_stellarium(self) -> None:
        """Start Stellarium TCP server."""
        try:
            self._stellarium = StellariumServer(
                self._pointing_state,
                goto_target=self._goto_target,
                on_client_connected=self._flash_status_led,
            )
            self._stellarium.start()
        except Exception as exc:
            logger.error("Failed to start Stellarium server: %s", exc)
            self._stellarium = None

    def startup_lx200(self) -> None:
        """Start LX200 TCP server.

        Binds 0.0.0.0:4030 so mobile apps (SkySafari, Stellarium Mobile) can
        reach it on the LAN. Always-on. The reported coordinate epoch follows
        the lx200.epoch config (JNow standard; J2000 for Stellarium Mobile PLUS).
        """
        try:
            self._lx200 = Lx200Server(
                self._pointing_state,
                goto_target=self._goto_target,
                app_version=self._app_version,
                report_j2000=(self._config.lx200_epoch == "j2000"),
                on_client_connected=self._flash_status_led,
            )
            self._lx200.start()
        except Exception as exc:
            logger.error("Failed to start LX200 server: %s", exc)
            self._lx200 = None

    def startup_webserver(self) -> None:
        """Start mobile web interface server."""
        try:
            self._webserver = WebServer(
                self._pointing_state,
                self._state_machine,
                self._goto_target,
                self._config,
                on_client_connected=self._flash_status_led,
                frame_buffer=self._frame_buffer,
                imu_attitude=lambda: self.imu_attitude,
                imu_snapshot=lambda: self.imu_snapshot,
                iphone_motion_service=self._iphone_motion_service,
                stellarium_object=lambda: self.stellarium_object,
                camera_controls=lambda: self.camera_controls,
                sync_state=lambda: {
                    "in_progress": self.sync_in_progress,
                    "candidates": [
                        {"idx": i, "name": f"Star #{i + 1}",
                         "ra_deg": c.ra, "dec_deg": c.dec, "magnitude": c.mag,
                         "pixel_x": c.x, "pixel_y": c.y}
                        for i, c in enumerate(self.sync_candidates or [])
                    ],
                    "selected_idx": self.sync_selected_idx,
                    "error": self.sync_error,
                },
                activity=lambda: {
                    "stellarium": {
                        "active": self.stellarium_has_client,
                        "address": self.stellarium_address,
                        "status": self.stellarium_status,
                        "object": self.stellarium_object,
                    },
                    "lx200": {
                        "active": self.lx200_active,
                        "address": self.lx200_address,
                        "epoch": self._config.lx200_epoch,
                    },
                    "webserver": {"url": self.web_url},
                    "audio_enabled": self.audio_enabled,
                },
                stellarium_location=lambda: (
                    (self.stellarium_status or {}).get("location")
                    if self.stellarium_status else None
                ),
                location=lambda: self.location,
                dev_mode=self._dev_mode,
                sample_active=lambda: self._sample_injector.active_name,
                actions=self,
            )
            self._webserver.start()
        except Exception as exc:
            logger.error("Failed to start web server: %s", exc)
            self._webserver = None

    @property
    def web_url(self) -> str | None:
        """LAN URL for the mobile web interface, or None if not running."""
        if self._webserver:
            return self._webserver.url
        return None

    def startup_camera(self) -> None:
        """Spawn camera subprocess, connect, handshake, restore settings.

        On first launch (config has no saved exposure/gain), each control is
        initialized to the midpoint of the range the camera reports ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â which
        differs by OS/camera backend, so we can't hardcode sensible defaults.

        With no USB video device attached (Linux), skips spawning
        camera_server ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â it would only fail and log its allowlist.
        """
        if not _usb_video_device_present():
            self._log_waiting_for_camera()
            return
        try:
            self._subprocess_mgr = SubprocessManager(
                self._frame_buffer, self._state_machine, self._config
            )
            hello = self._subprocess_mgr.start()
            logger.info("Camera connected: %s", hello)
            self._camera_wait_logged = False

            client = self._subprocess_mgr.client
            if client:
                for ctrl in client.controls:
                    cid = ctrl.get("id")
                    if cid not in ("exposure", "gain"):
                        continue
                    saved = self._config.exposure if cid == "exposure" else self._config.gain
                    if saved is None:
                        cmin = ctrl.get("min", 0)
                        cmax = ctrl.get("max", 0)
                        value = (cmin + cmax) // 2
                        logger.info(
                            "First-run %s = %d (midpoint of [%d, %d])",
                            cid, value, cmin, cmax,
                        )
                        if cid == "exposure":
                            self._config.exposure = value
                        else:
                            self._config.gain = value
                    else:
                        value = saved
                    client.set_control(cid, value)
                    client.update_cached_control(cid, value)
        except Exception as exc:
            logger.error("Failed to start camera: %s", exc)
            self._subprocess_mgr = None

    def retry_camera(self) -> bool:
        """Re-attempt camera startup on demand (e.g. user just plugged it in).

        Idempotent: if a camera is already connected, returns True without
        doing anything. Otherwise drops any stale SubprocessManager,
        re-runs startup_camera, and brings up the solver thread on success.
        Same code path as the initial boot, so the platform-specific risk
        surface (binary resolution, _kill_stale_server, Popen, handshake)
        is identical to what already runs once at every launch.
        Returns the post-attempt camera_connected state.
        """
        with self._camera_lock:
            if self._shutting_down.is_set():
                return False
            if self.camera_connected:
                return True
            # Stop the stale manager (ends any recovery loop still running)
            # and drop it so startup_camera builds a fresh one;
            # _kill_stale_server inside SubprocessManager._spawn_process will
            # reap any orphaned camera_server left over from the prior failure.
            stale, self._subprocess_mgr = self._subprocess_mgr, None
            if stale is not None:
                try:
                    stale.stop()
                except Exception as exc:
                    logger.warning("Error stopping stale camera manager: %s", exc)
            self.startup_camera()
            if not self.camera_connected:
                return False
            # Recovery may have left the engine in RECONNECTING / ERROR.
            if self._state_machine.state in (
                EngineState.RECONNECTING, EngineState.ERROR
            ):
                self._state_machine.transition(EngineState.SETUP)
            if self._solver_thread is None:
                self.startup_solver_thread()
            return True

    def start_camera_watchdog(self, interval_s: float = 10.0) -> None:
        """Keep retrying the camera in the background (headless mode).

        A headless Pi has no "Retry camera" click to fall back on: the
        service may boot before the camera is plugged in, and the
        SubprocessManager's own recovery gives up after 5 attempts. Every
        `interval_s` this checks for a missing camera and, once a USB
        video device is present, calls retry_camera(). It stays out of
        the way while SubprocessManager is mid-recovery.
        """
        if self._camera_watchdog is not None:
            return
        self._camera_watchdog = threading.Thread(
            target=self._camera_watchdog_loop,
            args=(interval_s,),
            name="camera-watchdog",
            daemon=True,
        )
        self._camera_watchdog.start()

    def start_status_led(self) -> None:
        """Show engine status on the Pi's LEDs (headless mode).

        Needs LEDs this process may write, which only the
        pushnav-headless service's root helper (evf.engine.led_helper)
        sets up; anywhere else this logs one line and does nothing.
        """
        if not self._config.led_enabled:
            logger.info("Status LED: disabled in config (led.enabled)")
            return
        leds = find_leds()
        if not leds:
            logger.info("Status LED: no writable LEDs, not used")
            return
        self._status_led = StatusLedController(
            lambda: (
                self._state_machine.state,
                self.camera_connected,
                self.consecutive_failures,
            ),
            leds,
        )
        self._status_led.start()
        self._goto_target.add_on_change(self._flash_on_new_target)
        logger.info("Status LED: using %s", ", ".join(sorted(leds)))

    def _flash_status_led(self) -> None:
        """Brief LED flash for a client connecting or sending a target.

        Called from the server threads; a no-op until start_status_led()
        has found writable LEDs.
        """
        led = self._status_led
        if led is not None:
            led.flash()

    def _flash_on_new_target(self) -> None:
        # GotoTarget also fires on clear(); only a new target flashes.
        if self._goto_target.read().active:
            self._flash_status_led()

    def _log_waiting_for_camera(self) -> None:
        if not self._camera_wait_logged:
            logger.info("Waiting for camera ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â plug it in to continue")
            self._camera_wait_logged = True

    def _camera_watchdog_loop(self, interval_s: float) -> None:
        while not self._shutting_down.wait(interval_s):
            mgr = self._subprocess_mgr
            if self.camera_connected or (mgr is not None and mgr.recovering):
                self._camera_wait_logged = False
                continue
            if not _usb_video_device_present():
                self._log_waiting_for_camera()
                continue
            if self.retry_camera():
                logger.info("Camera connected by watchdog")
                self._camera_wait_logged = False

    @staticmethod
    def _imu_quaternion_multiply(a, b):
        """Hamilton product for [w, x, y, z] quaternions."""
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    @classmethod
    def _imu_rotate_vector(cls, quaternion, vector):
        """Rotate a 3-vector by a [w, x, y, z] unit quaternion."""
        w, x, y, z = quaternion
        vx, vy, vz = vector
        qv = (0.0, vx, vy, vz)
        qc = (w, -x, -y, -z)
        rotated = cls._imu_quaternion_multiply(
            cls._imu_quaternion_multiply(quaternion, qv), qc
        )
        return rotated[1], rotated[2], rotated[3]

    # PUSHNAV_RADEC_PATCH_V1: camera optical axis must be transformed into telescope coordinates.
    @staticmethod
    @staticmethod
    def _angular_separation_deg(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
        """Return great-circle separation, or None for invalid sky coordinates."""
        import math
        try:
            values = tuple(float(v) for v in (ra1_deg, dec1_deg, ra2_deg, dec2_deg))
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(v) for v in values):
            return None
        ra1, dec1, ra2, dec2 = values
        # RA is an angle on [0, 360); declination is bounded by the celestial poles.
        if not (0.0 <= ra1 < 360.0 and 0.0 <= ra2 < 360.0):
            return None
        if not (-90.0 <= dec1 <= 90.0 and -90.0 <= dec2 <= 90.0):
            return None
        def vector(ra_deg, dec_deg):
            ra = math.radians(ra_deg)
            dec = math.radians(dec_deg)
            c = math.cos(dec)
            return (c * math.cos(ra), c * math.sin(ra), math.sin(dec))
        a = vector(ra1, dec1)
        b = vector(ra2, dec2)
        cross = (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
        cross_norm = math.sqrt(sum(v * v for v in cross))
        dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
        result = math.degrees(math.atan2(cross_norm, dot))
        return result if math.isfinite(result) else None

    @staticmethod
    def _camera_boresight_in_telescope(camera_from_telescope):
        """Return the camera +Z optical axis expressed in telescope coordinates.

        camera_from_telescope maps telescope-frame vectors into camera coordinates;
        therefore its transpose maps the camera boresight back into telescope space.
        """
        try:
            matrix = np.asarray(camera_from_telescope, dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                return None
            if not np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-2):
                return None
            determinant = float(np.linalg.det(matrix))
            if not np.isfinite(determinant) or not np.isclose(determinant, 1.0, atol=2e-2):
                return None
            vector = matrix.T @ np.asarray((0.0, 0.0, 1.0))
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm < 1e-9:
                return None
            vector = vector / norm
            return tuple(float(v) for v in vector)
        except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
            return None

    @staticmethod
    def _camera_telescope_boresight_offset_deg(camera_from_telescope):
        """Angular offset between telescope +X and camera +Z optical axes."""
        import math
        vector = Engine._camera_boresight_in_telescope(camera_from_telescope)
        if vector is None:
            return None
        dot = max(-1.0, min(1.0, float(vector[0])))
        return math.degrees(math.acos(dot))

    @classmethod
    def _imu_propagate_radec(cls, anchor, current_quaternion):
        """Propagate the plate-solved camera boresight through relative IMU motion."""
        import math

        try:
            q0 = tuple(float(v) for v in anchor.quaternion)
            q1 = tuple(float(v) for v in current_quaternion)
        except (AttributeError, TypeError, ValueError):
            return None
        if len(q0) != 4 or len(q1) != 4:
            return None

        norm0 = math.sqrt(sum(value * value for value in q0))
        norm1 = math.sqrt(sum(value * value for value in q1))
        if not math.isfinite(norm0) or not math.isfinite(norm1) or norm0 < 1e-9 or norm1 < 1e-9:
            return None
        q0 = tuple(value / norm0 for value in q0)
        q1 = tuple(value / norm1 for value in q1)

        try:
            telescope_to_sky = np.asarray(anchor.telescope_to_sky, dtype=float)
            boresight = np.asarray(
                getattr(anchor, "camera_boresight_telescope", (1.0, 0.0, 0.0)),
                dtype=float,
            )
        except (AttributeError, TypeError, ValueError):
            return None
        if (
            telescope_to_sky.shape != (3, 3)
            or not np.isfinite(telescope_to_sky).all()
            or boresight.shape != (3,)
            or not np.isfinite(boresight).all()
        ):
            return None
        boresight_norm = float(np.linalg.norm(boresight))
        if boresight_norm < 1e-9:
            return None
        boresight /= boresight_norm

        # q0^-1*q1 is the relative body rotation since the plate-solve anchor.
        q0_inverse = (q0[0], -q0[1], -q0[2], -q0[3])
        relative_body = cls._imu_quaternion_multiply(q0_inverse, q1)
        relative_norm = math.sqrt(sum(value * value for value in relative_body))
        if not math.isfinite(relative_norm) or relative_norm < 1e-9:
            return None
        relative_body = tuple(value / relative_norm for value in relative_body)

        current_boresight_body = cls._imu_rotate_vector(
            relative_body, tuple(float(v) for v in boresight)
        )
        sky_vector = telescope_to_sky @ np.asarray(current_boresight_body, dtype=float)
        sky_norm = float(np.linalg.norm(sky_vector))
        if sky_norm < 1e-9 or not math.isfinite(sky_norm):
            return None
        x, y, z = sky_vector / sky_norm
        new_ra = math.degrees(math.atan2(y, x)) % 360.0
        new_dec = math.degrees(math.atan2(z, math.hypot(x, y)))
        if not (math.isfinite(new_ra) and math.isfinite(new_dec)):
            return None
        return new_ra, new_dec

    def _propagate_imu_pointing(self) -> None:
        """Continuously propagate the last plate solve using relative IMU motion."""
        import math

        last_key = None
        last_timestamp_warning = 0.0
        while not self._imu_tracking_stop.wait(0.02):
            service = self._imu_service
            if service is None:
                continue

            anchor = self.plate_solve_anchor
            if anchor is None:
                continue

            try:
                snapshot = service.latest_snapshot
                if snapshot is None:
                    continue
                if getattr(snapshot, "continuity_id", 0) != getattr(anchor, "continuity_id", 0):
                    with self._plate_solve_anchor_lock:
                        if self._plate_solve_anchor == anchor:
                            self._plate_solve_anchor = None
                    logger.warning(
                        "IMU continuity changed; waiting for a fresh plate-solve anchor"
                    )
                    continue
                # Use the event timestamp (phone Unix time mapped into the host
                # monotonic domain), never the HTTP receipt time, for pointing.
                # A delayed upload must not make an old orientation look current.
                event_time = getattr(
                    snapshot, "event_time_monotonic", None
                )
                if event_time is None:
                    event_time = snapshot.received_at_monotonic
                sample_age = time.monotonic() - float(event_time)
                # UDP SensorLog is a live ~100 Hz stream, not a batched upload.
                # Stop using its last orientation promptly after the stream goes
                # stale; HTTP batch transports retain their wider receive window.
                transport = getattr(service, "_transport", None)
                maximum_sample_age = 0.75 if transport == "SensorLog UDP" else 3.0
                if sample_age < -0.5 or sample_age > maximum_sample_age:
                    now_mono = time.monotonic()
                    if now_mono - last_timestamp_warning >= 2.0:
                        http_received = getattr(
                            snapshot, "http_received_at_monotonic", None
                        )
                        receive_age = (
                            now_mono - float(http_received)
                            if http_received is not None else None
                        )
                        logger.warning(
                            "Skipping iPhone orientation: event age is %.3f s "
                            "(HTTP batch receive age %s); required event-age range "
                            "is -0.050 to %.3f s. Event age combines phone clock "
                            "offset and upload/batching delay; it is not safe to "
                            "silently shift old samples to the present.",
                            sample_age,
                            f"{receive_age:.3f}s" if receive_age is not None else "unknown",
                            maximum_sample_age,
                        )
                        last_timestamp_warning = now_mono
                    continue

                key = (anchor.frame_id, snapshot.device_time_us)
                if key == last_key:
                    continue

                propagated = self._imu_propagate_radec(
                    anchor, snapshot.quaternion
                )
                if propagated is None:
                    continue

                ra, dec = propagated
                if not (math.isfinite(ra) and math.isfinite(dec)):
                    continue

                applied = self._pointing_state.update_from_imu(
                    ra,
                    dec,
                    expected_last_success_timestamp=anchor.pointing_timestamp,
                )
                if applied:
                    last_key = key
            except Exception:
                logger.exception("IMU pointing propagation failed")

    def _try_auto_fit_iphone_alignment(self) -> bool:
        """Serialize automatic fits triggered by camera and retry workers."""
        lock = self._iphone_alignment_fit_lock
        if not lock.acquire(blocking=False):
            return False
        try:
            return self._try_auto_fit_iphone_alignment_locked()
        finally:
            lock.release()

    def _try_auto_fit_iphone_alignment_locked(self) -> bool:
        """Fit phone->telescope orientation from timestamp-matched plate solves."""
        service = self._iphone_motion_service
        workflow = self._imu_alignment_workflow
        camera_from_telescope = self._imu_camera_from_telescope
        if service is None or workflow is None or camera_from_telescope is None:
            return False
        with workflow._lock:
            pairs = tuple(workflow._camera_pairs)
        if len(pairs) < workflow.MIN_CAMERA_PAIRS:
            return False
        if not all(
            item.timestamp_quality == "callback"
            and item.clock_sync_verified
            and item.stationary_evidence is not None
            for item in pairs
        ):
            return False

        camera_matrices = [item.camera_to_sky for item in pairs]
        candidates = []
        for conjugate in (False, True):
            quaternions = [
                (q[0], -q[1], -q[2], -q[3]) if conjugate else q
                for q in (item.quaternion for item in pairs)
            ]
            try:
                matrix, rms, residuals = camera_from_telescope_from_pairs(
                    quaternions,
                    camera_matrices,
                    maximum_rms_deg=workflow.MAX_CAMERA_RMS_DEG,
                )
                candidates.append((rms, conjugate, matrix, residuals))
            except (ValueError, TypeError, np.linalg.LinAlgError):
                continue
        if not candidates:
            return False

        rms, conjugate, camera_from_phone, residuals = min(
            candidates, key=lambda item: item[0]
        )
        # C<-P = (C<-T) (T<-P), hence P<-T = inverse(C<-P) (C<-T).
        phone_from_telescope = np.linalg.inv(camera_from_phone) @ camera_from_telescope
        if (
            not np.isfinite(phone_from_telescope).all()
            or not np.allclose(
                phone_from_telescope.T @ phone_from_telescope, np.eye(3), atol=2e-2
            )
            or not np.isclose(np.linalg.det(phone_from_telescope), 1.0, atol=2e-2)
        ):
            logger.warning("Automatic iPhone alignment produced an invalid rotation.")
            return False

        path = service.config_dir / "iphone_alignment.json"
        payload = {
            "version": 1,
            "phone_from_telescope": phone_from_telescope.tolist(),
            "camera_from_phone": camera_from_phone.tolist(),
            "camera_from_telescope": camera_from_telescope.tolist(),
            "quaternion_conjugate": conjugate,
            "camera_fit_rms_deg": float(rms),
            "camera_fit_residuals_deg": [float(v) for v in residuals],
            "plate_solve_pair_count": len(pairs),
            "created_at_unix": time.time(),
            "method": "automatic_timestamp_matched_plate_solve_pairs",
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=service.config_dir,
                prefix="iphone_alignment.", suffix=".tmp", delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                json.dump(payload, handle, indent=2)
                handle.write("\\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            service.set_orientation_transform(
                phone_from_telescope.tolist(), conjugate=conjugate
            )
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

        self._imu_camera_capture_active = False
        logger.info(
            "Automatic iPhone-to-telescope alignment verified: %.2f deg RMS "
            "from %d plate-solve pairs (quaternion conjugate=%s).",
            rms, len(pairs), conjugate,
        )
        return True

    def _capture_plate_solve_anchor(
        self, pointing: PointingSnapshot, frame_timestamp: float, frame_id: int,
        frame_metadata=None,
    ) -> None:
        """Pair a celestial plate solve with the active IMU orientation."""
        workflow = self._imu_alignment_workflow
        service = self._imu_service

        if (
            self._iphone_motion_service is not None
            and workflow is not None
            and self._imu_camera_capture_active
            and pointing.valid
        ):
            latest_phone = self._iphone_motion_service.latest_snapshot
            if latest_phone is not None:
                epoch = latest_phone.continuity_id
                if self._iphone_alignment_continuity_id is None:
                    self._iphone_alignment_continuity_id = epoch
                elif epoch != self._iphone_alignment_continuity_id:
                    with workflow._lock:
                        workflow._camera_pairs.clear()
                        workflow._camera_fit = None
                    self._iphone_alignment_continuity_id = epoch
                    logger.warning(
                        "iPhone data continuity changed during automatic alignment; "
                        "discarded camera pairs and restarting the fit."
                    )
            try:
                workflow.capture_camera_pair(
                    pointing, frame_timestamp, frame_id, frame_metadata
                )
                self._try_auto_fit_iphone_alignment()
            except Exception as exc:
                logger.debug("Automatic iPhone alignment pair rejected: %s", exc)
                # A camera callback can precede the final SensorLog UDP samples
                # needed to cover the future half of the stationary window.
                # Retry off this callback thread; every retry repeats all gates.
                try:
                    workflow.schedule_camera_pair_retry(
                        pointing, frame_timestamp, frame_id, frame_metadata,
                        on_success=self._try_auto_fit_iphone_alignment,
                        retry_reason=getattr(
                            workflow, "_last_stationary_rejection", None
                        ),
                        should_stop=lambda: (
                            self._shutting_down.is_set()
                            or self._iphone_motion_service is None
                            or self._iphone_motion_service.latest_snapshot is None
                            or self._iphone_motion_service.latest_snapshot.continuity_id
                            != self._iphone_alignment_continuity_id
                        ),
                    )
                except Exception:
                    logger.exception("Could not schedule deferred iPhone camera-pair retry")
            if not self._iphone_motion_service.sensor_mapping_verified:
                with self._plate_solve_anchor_lock:
                    self._plate_solve_anchor = None
                return
        elif (
            workflow is not None
            and self._imu_camera_capture_active
            and pointing.valid
        ):
            try:
                workflow.capture_camera_pair(
                    pointing, frame_timestamp, frame_id, frame_metadata
                )
            except Exception as exc:
                logger.debug("IMU camera calibration pair rejected: %s", exc)

        camera_from_telescope = self._imu_camera_from_telescope
        sensor_mapping_verified = bool(
            service is not None
            and getattr(service, "sensor_mapping_verified", False)
        )
        if (
            not pointing.valid
            or service is None
            or not sensor_mapping_verified
            or camera_from_telescope is None
        ):
            with self._plate_solve_anchor_lock:
                self._plate_solve_anchor = None
            return

        orientation = service.orientation_at_host_time(frame_timestamp)
        if orientation is None:
            with self._plate_solve_anchor_lock:
                self._plate_solve_anchor = None
            latest = service.latest_snapshot
            latest_event_time = (
                getattr(latest, "event_time_monotonic", None)
                if latest is not None else None
            )
            if latest_event_time is None and latest is not None:
                latest_event_time = getattr(latest, "received_at_monotonic", None)
            apparent_lag = (
                float(frame_timestamp) - float(latest_event_time)
                if latest_event_time is not None else None
            )
            logger.warning(
                "Plate-solve IMU anchor unavailable: no phone orientation brackets camera frame; "
                "camera-minus-latest-phone event time = %s s (positive means phone data is behind). "
                "This can be device clock offset or upload/batching delay.",
                f"{apparent_lag:.3f}" if apparent_lag is not None else "unknown",
            )
            return

        device_time_us, quaternion = orientation
        current_snapshot = service.latest_snapshot
        if current_snapshot is None:
            with self._plate_solve_anchor_lock:
                self._plate_solve_anchor = None
            return
        camera_boresight_telescope = self._camera_boresight_in_telescope(
            camera_from_telescope
        )
        if camera_boresight_telescope is None:
            with self._plate_solve_anchor_lock:
                self._plate_solve_anchor = None
            logger.warning("Cannot create IMU anchor: camera-to-telescope rotation is invalid")
            return

        camera_to_sky = orientation_from_radec_roll(
            pointing.ra_j2000, pointing.dec_j2000, pointing.roll
        )
        telescope_to_sky = camera_to_sky @ camera_from_telescope

        anchor = PlateSolveAnchor(
            ra_j2000=pointing.ra_j2000,
            dec_j2000=pointing.dec_j2000,
            roll=pointing.roll,
            pointing_timestamp=pointing.last_success_timestamp,
            frame_timestamp=frame_timestamp,
            frame_id=frame_id,
            quaternion=tuple(quaternion),
            imu_device_time_us=device_time_us,
            telescope_to_sky=tuple(
                tuple(float(value) for value in row)
                for row in telescope_to_sky
            ),
            camera_boresight_telescope=tuple(
                float(value) for value in camera_boresight_telescope
            ),
            continuity_id=getattr(current_snapshot, "continuity_id", 0),
        )
        with self._plate_solve_anchor_lock:
            self._plate_solve_anchor = anchor

    def startup_solver_thread(self) -> None:
        """Create solver thread object (not started until user enables tracking)."""
        if self._solver:
            self._audio = AudioAlert(enabled=self._config.audio_enabled)
            self._solver_thread = SolverThread(
                self._solver,
                self._frame_buffer,
                self._pointing_state,
                self._state_machine,
                self._config,
                audio=self._audio,
                on_plate_solve=self._capture_plate_solve_anchor,
            )
            # Wire solver failure count into web server for audio event detection
            if self._webserver is not None:
                self._webserver._solver_failures = lambda: self.consecutive_failures

    # -- tracking lifecycle (Ãƒâ€šÃ‚Â§8.3) --------------------------------------------

    def skip_calibration(self) -> None:
        """Skip finder rotation calibration, proceed to tracking."""
        if self._state_machine.state == EngineState.CALIBRATE:
            if self._solver_thread:
                self._solver_thread.skip_calibrate()

    def use_previous_calibration(self) -> None:
        """Restore saved sync + finder rotation from config and start tracking.

        Only valid from SYNC state when config has saved calibration data.
        """
        if not self.camera_connected:
            logger.info("use_previous_calibration ignored ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â camera not connected")
            return
        if self._state_machine.state != EngineState.SYNC:
            return
        if not self._config.has_calibration:
            return
        if not self._solver_thread:
            logger.error("No solver thread available")
            return
        d_body = np.array(self._config.sync_d_body)
        self._solver_thread.set_sync_d_body(d_body)
        logger.info(
            "Using previous calibration: d_body=(%.6f, %.6f, %.6f) "
            "finder_rotation=%.1fÃƒâ€šÃ‚Â°",
            d_body[0], d_body[1], d_body[2],
            self._config.finder_rotation,
        )
        self._solver_thread.start()  # SYNC ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ WARMING_UP

    def calibrate_imu_stationary(self) -> None:
        """Run stationary gyro calibration using the active IMU stream."""
        service = self._imu_service
        if service is None:
            raise RuntimeError("IMU is not running")
        if self._iphone_motion_service is not None:
            raise RuntimeError("iPhone fused motion does not use the Arduino stationary gyro calibration.")
        service.calibrate_stationary_gyro()

    def imu_alignment_workflow_status(self) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            return {"available": False, "error": "IMU workflow is not running"}
        result = workflow.status()
        result["available"] = True
        result["camera_capture_active"] = self._imu_camera_capture_active
        if self._iphone_motion_service is not None:
            result["iphone_auto_alignment"] = True
            result["iphone_alignment_status"] = (
                "VERIFIED" if self._iphone_motion_service.sensor_mapping_verified
                else "COLLECTING_PLATE_SOLVE_PAIRS"
            )
        return result

    def imu_alignment_start_sweep(self, axis: str, direction: int) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            raise RuntimeError("IMU workflow is not running")
        workflow.start_sensor_sweep(axis, direction)
        return self.imu_alignment_workflow_status()

    def imu_alignment_finish_sweep(self) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            raise RuntimeError("IMU workflow is not running")
        return workflow.finish_sensor_sweep()

    def imu_alignment_fit_sensor(self) -> dict:
        workflow = self._imu_alignment_workflow
        service = self._imu_service
        if workflow is None or service is None:
            raise RuntimeError("IMU workflow is not running")
        result = workflow.fit_sensor_alignment()
        service.set_sensor_to_telescope(result["matrix"])
        # Do not combine a newly fitted sensor transform with an old camera
        # transform. Propagation stays disabled until camera fit is finalized.
        self._imu_camera_from_telescope = None
        with self._plate_solve_anchor_lock:
            self._plate_solve_anchor = None
        return result

    def imu_alignment_camera_capture(self, active: bool) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            raise RuntimeError("IMU workflow is not running")
        if active and workflow.status()["sensor_fit"] is None:
            raise ValueError("Fit sensor axes before collecting camera pairs")
        self._imu_camera_capture_active = bool(active)
        return self.imu_alignment_workflow_status()

    def imu_alignment_fit_camera(self) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            raise RuntimeError("IMU workflow is not running")
        self._imu_camera_capture_active = False
        return workflow.fit_camera_alignment()

    def imu_alignment_reset(self) -> dict:
        workflow = self._imu_alignment_workflow
        if workflow is None:
            raise RuntimeError("IMU workflow is not running")
        self._imu_camera_capture_active = False
        workflow.reset()
        return self.imu_alignment_workflow_status()

    def finalize_imu_alignment(self) -> dict:
        """Persist alignment only after independent geometry and provenance gates pass."""
        workflow = getattr(self, "_imu_alignment_workflow", None)
        service = getattr(self, "_imu_service", None)
        if workflow is None or service is None:
            raise RuntimeError("IMU workflow is not running")

        # measured_result() is itself a gate: it raises unless both robust fits pass.
        try:
            measured = workflow.measured_result()
        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Could not obtain qualified IMU calibration evidence: {exc}") from exc
        if not isinstance(measured, dict):
            raise RuntimeError("Calibration evidence is missing or malformed")

        timing = measured.get("camera_timing_evidence")
        if not isinstance(timing, dict):
            raise RuntimeError("Camera timing must have verified exposure-midpoint evidence")
        capture_mode = timing.get("capture_mode")
        timestamp_quality = timing.get("timestamp_quality")
        exposure_verified = timing.get("exposure_midpoint_verified") is True
        clock_verified = timing.get("clock_sync_verified") is True
        origin = str(timing.get("evidence_origin", "")).strip().lower()

        # Direct frame timing must be proven at the exposure midpoint. A bare sample
        # callback/QPC timestamp is not exposure timing. A separately qualified
        # stationary-capture workflow is accepted only with its full physical window.
        direct_midpoint = (
            capture_mode == "exposure_midpoint"
            and timestamp_quality == "exposure_midpoint"
            and exposure_verified
            and clock_verified
            and origin == "physical"
        )
        stationary_capture = (
            capture_mode == "stationary_capture"
            and timestamp_quality == "callback"
            and exposure_verified is False
            and origin == "physical"
            and isinstance(timing.get("stationary_window_evidence"), list)
            and len(timing["stationary_window_evidence"]) >= 3
            and isinstance(timing.get("pair_count"), (int, float))
            and timing.get("pair_count", 0) >= 3
        )
        if not (direct_midpoint or stationary_capture):
            raise RuntimeError(
                "Camera timing is not qualified: verified exposure-midpoint timing "
                "or complete physical stationary-capture evidence is required"
            )

        method = str(measured.get("calibration_method", "")).strip().lower()
        if not method.startswith("physical_") or any(
            token in method for token in ("synthetic", "simulated", "test_only", "manual")
        ):
            raise RuntimeError("Synthetic or non-physical calibration evidence cannot be finalized")

        if not getattr(service, "sensor_mapping_verified", False):
            raise RuntimeError("Sensor mapping is not applied and verified")

        # Require the original fit diagnostics, not just caller-supplied matrices.
        sensor_evidence = measured.get("sensor_evidence")
        camera_evidence = measured.get("camera_evidence")
        if not isinstance(sensor_evidence, dict) or not isinstance(camera_evidence, dict):
            raise RuntimeError("Both sensor and camera fit evidence must be present")
        import math
        for label, evidence, threshold_name in (
            ("sensor", sensor_evidence, "MAX_SENSOR_RMS_DEG"),
            ("camera", camera_evidence, "MAX_CAMERA_RMS_DEG"),
        ):
            try:
                rms = float(evidence["rms_deg"])
                limit = float(getattr(workflow, threshold_name))
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
                raise RuntimeError(f"{label.title()} fit evidence is incomplete") from exc
            if not math.isfinite(rms) or rms < 0.0 or not math.isfinite(limit) or rms > limit:
                raise RuntimeError(f"{label.title()} fit residual does not pass its acceptance limit")

        def validated_rotation(name):
            try:
                matrix = np.asarray(measured[name], dtype=float)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"{name} is missing or malformed") from exc
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise RuntimeError(f"{name} must be a finite 3x3 rotation matrix")
            if not np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-2, rtol=0.0):
                raise RuntimeError(f"{name} is not an orthonormal rotation matrix")
            determinant = float(np.linalg.det(matrix))
            if not math.isfinite(determinant) or not math.isclose(determinant, 1.0, abs_tol=2e-2):
                raise RuntimeError(f"{name} must be a proper right-handed rotation")
            return matrix

        sensor_matrix = validated_rotation("sensor_to_telescope")
        camera_matrix = validated_rotation("camera_from_telescope")

        # All checks above are deliberately before directory creation or file writes.
        config_path = self._config.path
        imu_dir = config_path.parent / "imu"
        alignment_path = imu_dir / "sensor_alignment.json"
        existing = {}
        if alignment_path.exists():
            try:
                with alignment_path.open("r", encoding="utf-8-sig") as handle:
                    existing = json.load(handle)
                if not isinstance(existing, dict):
                    raise ValueError("Existing alignment must be a JSON object")
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError(f"Cannot preserve existing alignment: {exc}") from exc

        existing.update({
            "sensor_to_telescope": sensor_matrix.tolist(),
            "mapping_status": "VERIFIED",
            "camera_from_telescope": camera_matrix.tolist(),
            "camera_from_telescope_status": "VERIFIED",
            "calibration_evidence": measured,
        })
        imu_dir.mkdir(parents=True, exist_ok=True)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=imu_dir,
                prefix="sensor_alignment.", suffix=".tmp", delete=False,
            ) as handle:
                temp_name = handle.name
                json.dump(existing, handle, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, alignment_path)
        except Exception:
            if temp_name and os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
            raise

        self._imu_camera_from_telescope = camera_matrix
        self._imu_camera_capture_active = False
        # __new__-constructed test instances and partially initialized engines may
        # not have the runtime lock; normal Engine instances always do.
        lock = getattr(self, "_plate_solve_anchor_lock", None)
        if lock is not None:
            with lock:
                self._plate_solve_anchor = None
        else:
            self._plate_solve_anchor = None
        return {"saved": True, "evidence": measured}

    def imu_alignment_status(self) -> dict:
        """Return persisted transforms together with verified live runtime state."""
        alignment_path = self._config.path.parent / "imu" / "sensor_alignment.json"
        saved = {}
        try:
            with alignment_path.open("r", encoding="utf-8-sig") as handle:
                value = json.load(handle)
            if isinstance(value, dict):
                saved = value
        except (OSError, ValueError, TypeError):
            pass

        service = self._imu_service
        sensor_verified = bool(
            service is not None
            and getattr(service, "sensor_mapping_verified", False)
        )
        camera_verified = self._imu_camera_from_telescope is not None

        with self._plate_solve_anchor_lock:
            anchor_available = self._plate_solve_anchor is not None

        thread = self._imu_tracking_thread
        tracking_active = bool(thread is not None and thread.is_alive())

        snapshot_available = False
        if service is not None:
            try:
                snapshot_available = service.latest_snapshot is not None
            except Exception:
                snapshot_available = False

        workflow = self._imu_alignment_workflow
        workflow_status = workflow.status() if workflow is not None else {}
        phone_status = (
            self._iphone_motion_service.status()
            if self._iphone_motion_service is not None else {}
        )
        sensorlog_udp_status = (
            self._sensorlog_udp_receiver.status()
            if self._sensorlog_udp_receiver is not None else None
        )

        return {
            "sensor_mapping_status": (
                "VERIFIED" if sensor_verified else "UNVERIFIED"
            ),
            "camera_alignment_status": (
                "VERIFIED" if camera_verified else "UNVERIFIED"
            ),
            "sensor_to_telescope": (
                np.linalg.inv(np.asarray(self._iphone_motion_service.phone_from_telescope)).tolist()
                if self._iphone_motion_service is not None
                and self._iphone_motion_service.phone_from_telescope is not None
                else (saved.get("sensor_to_telescope") if sensor_verified else None)
            ),
            "camera_from_telescope": (
                self._imu_camera_from_telescope.tolist()
                if camera_verified else None
            ),
            "celestial_propagation_enabled": bool(
                sensor_verified
                and camera_verified
                and tracking_active
                and snapshot_available
                and anchor_available
            ),
            # Flat compatibility fields are also consumed by the existing UI
            # diagnostics and older automated checks.
            "imu_tracking_active": tracking_active,
            "imu_snapshot_available": snapshot_available,
            "plate_solve_anchor_available": anchor_available,
            "diagnostics": {
                "sensor_service_present": service is not None,
                "sensor_mapping_verified": sensor_verified,
                "camera_transform_available": camera_verified,
                "tracking_thread_alive": tracking_active,
                "snapshot_available": snapshot_available,
                "plate_solve_anchor_available": anchor_available,
                "all_propagation_gates_pass": bool(
                    sensor_verified
                    and camera_verified
                    and tracking_active
                    and snapshot_available
                    and anchor_available
                ),
            },
            "iphone_camera_capture_active": bool(self._imu_camera_capture_active),
            "iphone_camera_pair_count": workflow_status.get("camera_pair_count"),
            "iphone_camera_pair_rejection": workflow_status.get(
                "last_camera_pair_rejection"
            ),
            "iphone_stationary_rejection": workflow_status.get(
                "last_stationary_rejection"
            ),
            "iphone_motion_status_available": bool(phone_status),
            "iphone_motion": phone_status,
            "iphone_event_age_s": phone_status.get("data_age_s"),
            "iphone_http_receive_age_s": phone_status.get("receive_age_s"),
            "iphone_event_time_lag_s": phone_status.get(
                "event_time_lag_at_last_receive_s"
            ),
            "sensorlog_udp": sensorlog_udp_status,
        }

    def save_imu_alignment(
        self,
        sensor_to_telescope,
        camera_from_telescope,
        confirm_physical_alignment: bool,
    ) -> None:
        """Reject manual matrix submission; calibration must be evidence-based."""
        raise ValueError(
            "Manual alignment matrices are disabled. Use the guided physical "
            "sweep and paired plate-solve calibration workflow."
        )

    def step_advance(self) -> None:
        """Advance the wizard: SETUP ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ SYNC ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ SYNC_CONFIRM ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ CALIBRATE ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ WARMING_UP, or stop."""
        state = self._state_machine.state
        logger.info("step_advance called, state=%s", state.value)
        # Every forward step needs camera frames. Only the "stop tracking"
        # branch (WARMING_UP/TRACKING ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ SETUP) works without a camera.
        if not self.camera_connected and state not in (
            EngineState.WARMING_UP, EngineState.TRACKING,
        ):
            logger.info("step_advance ignored ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â camera not connected")
            return
        if state == EngineState.SETUP:
            self._state_machine.transition(EngineState.SYNC)
        elif state == EngineState.SYNC:
            if not self._solver:
                logger.error("No solver available")
                return
            if not self._sync_lock.acquire(blocking=False):
                return  # solve already in progress
            self._sync_error = None
            threading.Thread(
                target=self._perform_sync_solve, name="sync-solve", daemon=True
            ).start()
        elif state == EngineState.SYNC_CONFIRM:
            self._confirm_sync()
        elif state == EngineState.CALIBRATE:
            self.skip_calibration()
        elif state in (EngineState.WARMING_UP, EngineState.TRACKING):
            if self._solver_thread:
                self._solver_thread.stop()
                self._solver_thread.set_sync_d_body(None)
            self._clear_sync_data()
            state = self._state_machine.state
            if state in (EngineState.WARMING_UP, EngineState.TRACKING):
                self._state_machine.transition(EngineState.SETUP)

    # -- two-phase sync -------------------------------------------------------

    def _perform_sync_solve(self) -> None:
        """Background thread: solve frame, build candidates, transition to SYNC_CONFIRM."""
        try:
            frame_data, _, _ = self._frame_buffer.get()
            if frame_data is None:
                self._sync_error = "No camera frame available"
                return
            result = self._solver.solve_frame(frame_data)
            if not PlateSolver.is_valid(
                result, self._config.min_matches, self._config.max_prob
            ):
                self._sync_error = (
                    "Plate solve failed \u2014 ensure stars are visible and retry"
                )
                return
            candidates = build_sync_candidates(
                result["matched_centroids"],
                result["matched_stars"],
                result["image_size"],
            )
            if not candidates:
                self._sync_error = (
                    "No suitable stars found \u2014 adjust framing and retry"
                )
                return
            self._sync_candidates = candidates
            self._sync_selected_idx = auto_select(candidates, result["image_size"])
            self._sync_camera_ra = result["RA"]
            self._sync_camera_dec = result["Dec"]
            self._sync_camera_roll = result["Roll"]
            self._state_machine.transition(EngineState.SYNC_CONFIRM)
        except Exception as exc:
            logger.error("Sync solve failed: %s", exc)
            self._sync_error = str(exc)
        finally:
            self._sync_lock.release()

    def _confirm_sync(self) -> None:
        """Compute body-frame sync from single point and start calibration."""
        if not self._sync_candidates or self._sync_selected_idx is None:
            return
        if not self._solver_thread:
            logger.error("No solver thread available")
            return
        target = self._sync_candidates[self._sync_selected_idx]
        d_body = compute_body_frame_sync(
            self._sync_camera_ra,
            self._sync_camera_dec,
            self._sync_camera_roll,
            target.ra,
            target.dec,
        )
        logger.info(
            "Body-frame sync: cam=(%.4f, %.4f, roll=%.1f) "
            "target=(%.4f, %.4f) star_mag=%.1f d_body=(%.6f, %.6f, %.6f)",
            self._sync_camera_ra, self._sync_camera_dec, self._sync_camera_roll,
            target.ra, target.dec, target.mag,
            d_body[0], d_body[1], d_body[2],
        )
        self._solver_thread.set_sync_d_body(d_body)
        self._config.sync_d_body = d_body.tolist()
        self._solver_thread.start_calibrate(
            self._sync_camera_ra,
            self._sync_camera_dec,
            self._sync_camera_roll,
        )  # SYNC_CONFIRM ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ CALIBRATE

    def sync_retry(self) -> None:
        """Go back to SYNC to redo the current solve (preserves earlier pairs)."""
        if self._state_machine.state == EngineState.SYNC_CONFIRM:
            self._sync_candidates = None
            self._sync_selected_idx = None
            self._sync_error = None
            self._state_machine.transition(EngineState.SYNC)

    def set_sync_selected(self, idx: int) -> None:
        """Called by UI when user taps a candidate."""
        if self._sync_candidates and 0 <= idx < len(self._sync_candidates):
            self._sync_selected_idx = idx

    def _clear_sync_data(self) -> None:
        self._sync_candidates = None
        self._sync_selected_idx = None
        self._sync_error = None

    @property
    def sync_candidates(self) -> list[SyncCandidate] | None:
        return self._sync_candidates

    @property
    def sync_selected_idx(self) -> int | None:
        return self._sync_selected_idx

    @property
    def sync_error(self) -> str | None:
        return self._sync_error

    @property
    def sync_in_progress(self) -> bool:
        return self._sync_lock.locked()

    # -- camera control (Ãƒâ€šÃ‚Â§8.4) ------------------------------------------------

    def set_control(self, control_id: str, value: int) -> None:
        """Send a camera control change and persist to config."""
        client = self._subprocess_mgr.client if self._subprocess_mgr else None
        if client:
            client.set_control(control_id, value)
        # Persist to config
        if control_id == "exposure":
            self._config.exposure = value
        elif control_id == "gain":
            self._config.gain = value

    # -- shutdown (Ãƒâ€šÃ‚Â§8.5) ------------------------------------------------------

    def shutdown(self) -> None:
        """Graceful shutdown. Each step with independent timeout."""
        logger.info("Shutting down")
        self._shutting_down.set()

        # 0a. Stop the status LED first so it can't show a stale state while
        # subsystems go down (the service's ExecStopPost restores the LEDs).
        if self._status_led:
            try:
                self._status_led.stop()
            except Exception as exc:
                logger.error("Error stopping status LED: %s", exc)

        # 0. Stop sample injector (so it stops writing frames before solver stops)
        try:
            self._sample_injector.stop()
        except Exception as exc:
            logger.error("Error stopping sample injector: %s", exc)

        # 1. Stop solver thread
        if self._solver_thread:
            try:
                self._solver_thread.stop(timeout=2)
            except Exception as exc:
                logger.error("Error stopping solver: %s", exc)

        # 1a. Cancel deferred iPhone camera-pair retries before stopping sensors.
        if self._imu_alignment_workflow is not None:
            try:
                self._imu_alignment_workflow.stop_camera_pair_retries(timeout=1.0)
            except Exception as exc:
                logger.error("Error stopping iPhone camera-pair retries: %s", exc)

        # 1b. Stop IMU pointing propagation before its source service.
        self._imu_tracking_stop.set()
        if self._imu_tracking_thread:
            self._imu_tracking_thread.join(timeout=1.0)
            self._imu_tracking_thread = None

        # 1c. Stop SensorLog UDP input before the shared iPhone service.
        if self._sensorlog_udp_receiver:
            try:
                self._sensorlog_udp_receiver.stop()
            except Exception as exc:
                logger.error("Error stopping SensorLog UDP receiver: %s", exc)
            self._sensorlog_udp_receiver = None

        # 1d. Stop IMU reader
        if self._imu_service:
            try:
                self._imu_service.stop()
            except Exception as exc:
                logger.error("Error stopping IMU: %s", exc)

        # 2. Stop Stellarium server
        if self._stellarium:
            try:
                self._stellarium.stop(timeout=2)
            except Exception as exc:
                logger.error("Error stopping Stellarium: %s", exc)

        # 2b. Stop LX200 server
        if self._lx200:
            try:
                self._lx200.stop(timeout=2)
            except Exception as exc:
                logger.error("Error stopping LX200 server: %s", exc)

        # 3a. Stop web server
        if self._webserver:
            try:
                self._webserver.stop(timeout=2)
            except Exception as exc:
                logger.error("Error stopping web server: %s", exc)

        # 3. Terminate camera subprocess. Taking _camera_lock waits out any
        # retry already in flight (_shutting_down refuses new ones), so no
        # camera_server can be spawned after we've stopped the manager.
        locked = self._camera_lock.acquire(timeout=30)
        try:
            if self._subprocess_mgr:
                try:
                    self._subprocess_mgr.stop()
                except Exception as exc:
                    logger.error("Error stopping camera: %s", exc)
        finally:
            if locked:
                self._camera_lock.release()

        # 4. Save config
        try:
            self._config.save()
        except Exception as exc:
            logger.error("Error saving config: %s", exc)

        # 5. Flush logs
        logger.info("Shutdown complete")
        logging.shutdown()

    # -- internal -------------------------------------------------------------

    def _log_version(self) -> None:
        try:
            with open(_VERSION_PATH) as f:
                version = json.load(f)
            logger.info("EVF version: %s", version)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.warning("Could not read VERSION.json: %s", exc)

