import Foundation
import Combine
import CoreMotion
import UIKit

@MainActor
final class PushNavModel: ObservableObject {
    @Published var endpoint = UserDefaults.standard.string(forKey: "pushnav.endpoint") ?? ""
    @Published var isStreaming = false
    @Published var status = "Not connected"
    @Published var sent = 0
    @Published var errors = 0
    @Published var rateHz = 0.0
    @Published var lastResponse = "—"

    private let motion = CMMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "PushNavMobile.CoreMotion"
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private var timer: DispatchSourceTimer?
    private var batch: [[String: Any]] = []
    private let lock = NSLock()
    private var sampleCount = 0
    private var rateStart = Date()
    private var inFlight = false

    func start() {
        guard !isStreaming else { return }
        guard let url = URL(string: endpoint), ["http", "https"].contains(url.scheme?.lowercased() ?? ""),
              url.host != nil else {
            status = "Enter the full PushNav push URL, including /i/<token>."
            return
        }
        guard motion.isDeviceMotionAvailable else {
            status = "Core Motion device-motion is unavailable."
            return
        }
        UserDefaults.standard.set(endpoint, forKey: "pushnav.endpoint")
        UIApplication.shared.isIdleTimerDisabled = true
        motion.deviceMotionUpdateInterval = 0.01

        motion.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
            guard let d = data else { return }
            self?.append(name: "accelerometer", time: Date().timeIntervalSince1970,
                         values: ["x": d.acceleration.x * 9.80665,
                                  "y": d.acceleration.y * 9.80665,
                                  "z": d.acceleration.z * 9.80665])
        }
        motion.startGyroUpdates(to: queue) { [weak self] data, _ in
            guard let d = data else { return }
            self?.append(name: "gyroscope", time: Date().timeIntervalSince1970,
                         values: ["x": d.rotationRate.x, "y": d.rotationRate.y, "z": d.rotationRate.z])
        }
        motion.startMagnetometerUpdates(to: queue) { [weak self] data, _ in
            guard let d = data else { return }
            self?.append(name: "magnetometer", time: Date().timeIntervalSince1970,
                         values: ["x": d.magneticField.x, "y": d.magneticField.y, "z": d.magneticField.z])
        }
        motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] dm, _ in
            guard let d = dm else { return }
            self?.recordOrientationAndGravity(d)
        }

        let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        t.schedule(deadline: .now() + .milliseconds(250), repeating: .milliseconds(250))
        t.setEventHandler { [weak self] in
            Task { @MainActor in self?.flush() }
        }
        t.resume()
        timer = t
        isStreaming = true
        status = "Collecting sensors; connecting to PushNav…"
        rateStart = Date()
        sampleCount = 0
    }

    func stop() {
        motion.stopDeviceMotionUpdates()
        motion.stopAccelerometerUpdates()
        motion.stopGyroUpdates()
        motion.stopMagnetometerUpdates()
        timer?.cancel()
        timer = nil
        isStreaming = false
        UIApplication.shared.isIdleTimerDisabled = false
        status = "Stopped"
        flush()
    }

    private func recordOrientationAndGravity(_ d: CMDeviceMotion) {
        let q = d.attitude.quaternion
        let a = d.attitude
        let now = Date().timeIntervalSince1970
        append(name: "orientation", time: now,
               values: ["qw": q.w, "qx": q.x, "qy": q.y, "qz": q.z,
                        "roll": a.roll, "pitch": a.pitch, "yaw": a.yaw])
        append(name: "gravity", time: now,
               values: ["x": d.gravity.x * 9.80665, "y": d.gravity.y * 9.80665,
                        "z": d.gravity.z * 9.80665])
        lock.lock()
        sampleCount += 1
        let elapsed = Date().timeIntervalSince(rateStart)
        if elapsed >= 2 {
            let hz = Double(sampleCount) / elapsed
            Task { @MainActor in self.rateHz = hz }
            sampleCount = 0
            rateStart = Date()
        }
        lock.unlock()
    }

    private func append(name: String, time: TimeInterval, values: [String: Double]) {
        let record: [String: Any] = [
            "name": name,
            "time": Int64(time * 1_000_000_000),
            "values": values
        ]
        lock.lock()
        batch.append(record)
        lock.unlock()
    }

    private func flush() {
        lock.lock()
        guard !batch.isEmpty, !inFlight else { lock.unlock(); return }
        let payload = batch
        batch.removeAll(keepingCapacity: true)
        inFlight = true
        lock.unlock()

        guard let url = URL(string: endpoint) else {
            finish(success: false, message: "Invalid URL", payload: payload)
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 5
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("PushNavMobile/0.2", forHTTPHeaderField: "User-Agent")
        do {
            request.httpBody = try JSONSerialization.data(withJSONObject: ["payload": payload])
        } catch {
            finish(success: false, message: error.localizedDescription, payload: payload)
            return
        }
        URLSession.shared.dataTask(with: request) { [weak self] _, response, error in
            let http = response as? HTTPURLResponse
            let ok = error == nil && (200...299).contains(http?.statusCode ?? 0)
            let message = error?.localizedDescription ?? "HTTP \(http?.statusCode ?? 0)"
            self?.finish(success: ok, message: message, payload: payload)
        }.resume()
    }

    private func finish(success: Bool, message: String, payload: [[String: Any]]) {
        lock.lock()
        inFlight = false
        if !success, batch.count + payload.count <= 20000 {
            batch.insert(contentsOf: payload, at: 0)
        }
        lock.unlock()
        Task { @MainActor in
            if success {
                sent += payload.count
                status = "Streaming"
                lastResponse = message
            } else {
                errors += 1
                status = "Retrying after: \(message)"
                lastResponse = message
            }
        }
    }
}
