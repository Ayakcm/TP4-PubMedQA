from streamlit.testing.v1 import AppTest
from src.inference import Encoder, reload_policy, predict
import json

at = AppTest.from_file("app.py", default_timeout=180).run()
assert not at.exception and not at.error
at.button[0].click().run()
assert at.warning
examples = json.load(open("results/examples.json", encoding="utf8"))
name = next(iter(examples))
at.selectbox[0].select(name).run()
at.button[0].click().run()
assert not at.exception and not at.error, list(at.error)
actual = at.success[0].value.lower()
expected = predict(Encoder(), reload_policy(), *examples[name])[0]
assert actual == expected
print("Streamlit matches reloaded policy", name, actual)
