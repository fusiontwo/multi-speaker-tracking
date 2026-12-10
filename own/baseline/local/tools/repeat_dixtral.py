"""Repeat the native Table 4 raw-audio evaluation in the independent installation."""
import os
import time

from dixtral_qa_native_batch import base, root

primary = root/'outputs/dixtral-native-qa/native-summary.json'
while not primary.is_file():
    time.sleep(45)
python = root/'env/dixtral-independent/bin/python'
os.execv(python, [str(python), '-u', str(base/'tools/dixtral_qa_native.py'), 'independent'])
