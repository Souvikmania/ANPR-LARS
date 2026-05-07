import py_compile
import pathlib

errors = []
for p in pathlib.Path('.').rglob('*.py'):
    try:
        py_compile.compile(str(p), doraise=True)
    except Exception as e:
        errors.append((p, e))

if errors:
    for p, e in errors:
        print('FAILED', p, e)
    raise SystemExit(f"{len(errors)} file(s) failed to compile")

print('py_compile complete')
