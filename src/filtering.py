import pandas as pd
from pandas import DataFrame
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH

tqdm.pandas()
DetectorFactory.seed = 0 # make results reproduceable for lang detect

def remove_non_eng(df:DataFrame, text_col:str) -> DataFrame:
    df = df[df[text_col].progress_apply(is_eng)]
    return df

def is_eng(text: str):
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False

def remove_short(df:DataFrame, text_col:str, min_words:int) ->DataFrame:
    n_tokens = df[text_col].str.split().str.len()
    return df[n_tokens >= min_words] 


# helper function to remove_near_dup
# Makes a MinHash object for each text block given.
def make_minhash(text, num_perm=128):
    m = MinHash(num_perm=num_perm)
    for word in set(text.split()):
        m.update(word.encode("utf8"))
    return m

def remove_near_dup(df:pd.DataFrame, text_col:str, threshold:float) -> pd.DataFrame:
    lsh = MinHashLSH(threshold, num_perm=128)
    keep_idx = []

    print("Searching for near duplicates: ")
    for idx, text in tqdm(df[text_col].items(), total=len(df)):
        m = make_minhash(text)
        if not lsh.query(m):        # If there is not a "valid/close enough" minhash in lsh yet
            lsh.insert(str(idx), m)
            keep_idx.append(idx)

    return df.loc[keep_idx]