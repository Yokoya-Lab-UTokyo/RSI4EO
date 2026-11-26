"""Print the command-line flags for a JSON option file, one token per line.

key_name -> --key-name; true -> bare flag; false / null -> omitted; lists -> several values.
"""
import json
import sys

cfg = json.load(open(sys.argv[1]))
args = []
for key, value in cfg.items():
    if value is None or value is False:
        continue
    args.append('--' + key.replace('_', '-'))
    if value is not True:
        args.extend([str(v) for v in value] if isinstance(value, list) else [str(value)])
print('\n'.join(args))
