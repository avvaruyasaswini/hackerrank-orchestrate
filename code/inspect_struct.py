from google.genai import types
import inspect, json
def show(name, obj):
    print('\n===', name, '===')
    try:
        print('callable:', callable(obj))
        print('signature:', inspect.signature(obj))
    except Exception as e:
        print('inspect error:', e)
    try:
        print('doc:', (obj.__doc__ or '')[:400])
    except Exception:
        pass

for n in ['GenerateContentConfig','CustomOutputFormatConfig','JSONSchema','ResponseFormat','CustomOutputFormatConfigDict']:
    obj = getattr(types, n, None)
    if obj is None:
        print('\nMissing type:', n)
    else:
        show(n, obj)

print('\nGenerateContentConfig fields:')
print(types.GenerateContentConfig.__pydantic_fields__.keys())
print('\nCustomOutputFormatConfig fields:')
print(types.CustomOutputFormatConfig.__pydantic_fields__.keys())
print('\nJSONSchema fields:')
print(types.JSONSchema.__pydantic_fields__.keys())
