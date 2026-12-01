import subprocess
import sys

commands = [
    [sys.executable, "-m", "src.data"],
    [sys.executable, "-m", "src.eda"],
    [sys.executable, "-m", "src.train"],
    [sys.executable, "-m", "src.evaluate"],
]
for command in commands:
    print("\\n>>>", " ".join(command), flush=True)
    subprocess.run(command, check=True)
print("\\nPipeline completed successfully.")
