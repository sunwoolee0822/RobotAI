from jinja2 import Template

틀 = Template("You are {{name}}, age {{age}}. Your BDI-II score is {{bdi_score}}.")
프로필 = {"name": "Elena", "age": 41, "bdi_score": 35}
print(틀.render(**프로필))