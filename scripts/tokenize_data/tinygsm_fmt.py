import re

DOCSTRING = re.compile(r'\n[ \t]*("""|\'\'\')[\s\S]*?\1[ \t]*', re.M)

def tinygsm_text(question, code):
    """Question as plain text, then the code with its (duplicate) docstring removed."""
    return question.strip() + "\n" + DOCSTRING.sub("", code, count=1).strip() + "\n"
