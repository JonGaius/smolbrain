import os, sys
def count(root, exts):
    files = lines = 0
    for d, _, names in os.walk(root):
        if "__pycache__" in d or "/tests" in d or "/test/" in d + "/":
            continue
        for n in names:
            if os.path.splitext(n)[1] in exts:
                files += 1
                ext = os.path.splitext(n)[1]
                for l in open(os.path.join(d, n), errors="ignore"):
                    s = l.strip()
                    if s and not s.startswith("#" if ext == ".py" else "//"):
                        lines += 1
    return files, lines
for root in sys.argv[1:]:
    f, l = count(root, {".py"})
    fc, lc = count(root, {".c", ".h", ".cpp", ".cc", ".cu", ".metal"})
    print(f"{root.split('/')[-1]}: {l:,} lines of Python in {f} files; {lc:,} lines of C/C++ in {fc} files (installed as source)")
