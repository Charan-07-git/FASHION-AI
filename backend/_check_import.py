import sys

sys.path.insert(0, "/home/charancherry/fashion-ai-project/backend")

import app.main  # noqa: E402

print("IMPORT OK")
print("log_level =", app.main.settings.log_level)
print("log_format =", app.main.settings.log_format)
