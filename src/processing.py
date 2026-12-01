import spacy
from tqdm import tqdm
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"]) # parser analyzes grammatical structure, ner identifies names, people, organizations, etc

# for stopwords, because negations are important in semantics but are counted as stop words
NEGATIONS = {"not", "no", "nor", "never", "n't", "cannot"}


# decide if the given token should be kept according to the specifications given
def keep_token(t, remove_stopwords=False) -> bool:
    if t.is_space or t.is_punct:
        return False
    if remove_stopwords and t.is_stop:
        return False
    return True

def process(texts, lemmatize=True, remove_stopwords=False, protect_negations=True):
    out = []
    docs = nlp.pipe(texts, batch_size=500, n_process=1)

    for w in NEGATIONS:
        nlp.vocab[w].is_stop = not protect_negations

    for doc in tqdm(docs, total=len(texts)):
        words = []
        for tok in doc:
            if keep_token(tok, remove_stopwords):
                words.append(tok.lemma_ if lemmatize else tok.text)
        out.append(" ".join(words))
    return out

    