import sys
from pathlib import Path

# make `import ensclassifier` (and the tests' synthetic helper) work wherever pytest is launched from
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
