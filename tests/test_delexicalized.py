from types import SimpleNamespace
from name_that_llm.delexicalized import delexicalize


def test_delexicalize():
    def token(text, pos, punct=False, space=False):
        return SimpleNamespace(text=text, pos_=pos, is_punct=punct, is_space=space)
    doc = [token('It','PRON'), token('is','AUX'), token(' ','SPACE',space=True), token('complex','ADJ'), token('.','PUNCT',punct=True)]
    assert delexicalize(doc) == 'it is @ADJ .'
