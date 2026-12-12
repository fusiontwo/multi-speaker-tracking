"""Run the Table 4 primary evaluation using the authors' four-question batches."""
import os

from dixtral_qa_native_batch import base, root

python = root/'env/dixtral-gpu/bin/python'
os.execv(python, [str(python), '-u', str(base/'tools/dixtral_qa_native.py'), 'primary'])
