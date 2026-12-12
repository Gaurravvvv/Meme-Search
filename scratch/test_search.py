import traceback
import sys
import os

# Add api to path
sys.path.insert(0, os.path.abspath('api'))

try:
    from app import search, sv, initialize
    initialize()
    print(search('raju', mode='both'))
except Exception as e:
    traceback.print_exc()
