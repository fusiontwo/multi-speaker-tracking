"""Check access to the paper router model without a generation request.

Credential values, headers and API error bodies are never printed or saved.
Use through scripts.with_openai_key; model access does not verify billing quota.
"""
import json
import os
import sys
import urllib.error
import urllib.request


def main():
    key=os.environ.get('OPENAI_API_KEY')
    if not key:
        print('No API credential in this process. Run scripts.configure_openai, then use scripts.with_openai_key.')
        return 2
    if not key.isascii() or any(character.isspace() for character in key):
        print('The credential format is invalid; its contents are withheld.')
        return 2
    request=urllib.request.Request('https://api.openai.com/v1/models/gpt-4o-mini',
        headers={'Authorization':'Bearer '+key})
    try:
        with urllib.request.urlopen(request,timeout=30) as response:
            result=json.load(response)
    except urllib.error.HTTPError as error:
        explanations={401:'Authentication failed.',403:'Model-metadata access denied; check restricted-key read permissions. Generation access was not tested.',
            404:'The requested router model is unavailable to this project.',429:'The request was rate-limited; check project limits.'}
        print('HTTP '+str(error.code)+': '+explanations.get(error.code,'Model-access check failed.'))
        return 1
    except (urllib.error.URLError,TimeoutError):
        print('The API connection failed or timed out; no credential details were logged.')
        return 1
    if result.get('id')!='gpt-4o-mini':
        print('Unexpected model identifier; do not substitute a router model automatically.')
        return 1
    print('Authentication and gpt-4o-mini model-metadata access confirmed. No generation was requested. Billing/quota is not verified by this check.')
    return 0


if __name__=='__main__':sys.exit(main())
