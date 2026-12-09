import os, tempfile
os.environ["STOCK_HOME"] = tempfile.mkdtemp()   # isolate data/models/chain from the real project
