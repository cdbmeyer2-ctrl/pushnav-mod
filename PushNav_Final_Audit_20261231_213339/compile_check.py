import pathlib, py_compile, sys

root = pathlib.Path(sys.argv[1])
skip = {".venv", ".git", "node_modules", "__pycache__", "build", "dist"}

files = [
    p for p in root.rglob("*.py")
    if not any(part in skip for part in p.parts)
]

errors = []

for p in files:
    try:
        py_compile.compile(str(p), doraise=True)
    except Exception as e:
        errors.append((str(p), repr(e)))

print("Python files checked:", len(files))
print("Compile errors:", len(errors))

for p, e in errors:
    print("ERROR:", p, e)

sys.exit(1 if errors else 0)
