from google.genai import types
import json
print('Available types names:')
names = [n for n in dir(types) if not n.startswith('_')]
print(json.dumps(names, indent=2))
# Find relevant classes
candidates = [n for n in names if any(k in n.lower() for k in ['response','format','generate','content','part'])]
print('\nCandidates:', candidates)
# Print GenerateContentConfig signature
import inspect
print('\nGenerateContentConfig signature:')
print(inspect.signature(types.GenerateContentConfig))
print('\nAttributes on GenerateContentConfig:')
print([a for a in dir(types.GenerateContentConfig) if not a.startswith('_')])
# Show doc
print('\nGenerateContentConfig doc:')
print(types.GenerateContentConfig.__doc__[:1000])
# Show if ResponseFormat exists
print('\nHas ResponseFormat:', hasattr(types, 'ResponseFormat'))
if hasattr(types, 'ResponseFormat'):
    print('ResponseFormat attrs:', [a for a in dir(types.ResponseFormat) if not a.startswith('_')])
# Show Part class and how to create text part
print('\ntypes.Part members sample:')
print([a for a in dir(types.Part) if not a.startswith('_')][:50])
print('Part.from_text signature:', inspect.signature(types.Part.from_text))
