from src import cleaning as c
from src import filtering as f
from src import processing as p
from tqdm import tqdm
from collections.abc import Callable
import pandas as pd


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.log = []

    # keep track of every change after a modification to df
    def _record(self, step, df, text_col="text_clean"):
        self.log.append({
            "step": step,
            "docs": len(df),
            "tokens": int(df[text_col].str.split().str.len().sum()),
        })


    def run(self, df:pd.DataFrame) :
        cfg = self.cfg
        self._record("raw", df, text_col=cfg["text_col"])
        tqdm.pandas()
        
        cleaner = build_clean(cfg["cleaning"]) # cleaner function
        df = df.copy() # so we don't modify the original df
        print("\n-------------Cleaning-------------\n")
        df["text_clean"] = df[cfg["text_col"]].fillna("").progress_apply(cleaner)
        self._record("cleaned", df)

        # filteirng
        print("\n-------------Filtering-------------\n")
        fltr = cfg["filtering"]
        df = f.remove_short(df, "text_clean", fltr["min_tokens"])
        self._record("min length", df)

        if fltr["exact_dedup"]:
            df = df.drop_duplicates("text_clean")
            self._record("exact dedup", df)
        if fltr["english_only"]:
            df = f.remove_non_eng(df, "text_clean")
            self._record("eng only", df)
        if fltr["near_dedup"]:
            df = f.remove_near_dup(df, "text_clean", fltr["near_dedup_threshold"])
            self._record("near dedup", df)

        # spaCy processing

        print("\n-------------Linguistics Processing-------------\n")
        prcs = cfg["processing"]
        df = df.reset_index(drop=True) 
        # we need to reset the indices, because after dropping,
        # we can't be sure df's indices are not without gaps

        df["text_processed"] = p.process(df["text_clean"].to_list(), 
                                        lemmatize=prcs["lemmatize"], 
                                        remove_stopwords=prcs["remove_stopwords"], 
                                        protect_negations=prcs["protect_negations"])
        # the types match here because pandas converts string lists to series automatically
        return df, pd.DataFrame(self.log)



def build_clean(cfg) -> Callable[[str], str]:
    steps = []

    if cfg["fix_unicode"]:
        steps.append(c.fix_unicode)
    if cfg["strip_html"]:
        steps.append(c.strip_html)
    if cfg["urls"] == c.RepDelLeave.REPLACE:
        steps.append(c.replace_urls)
    elif cfg["urls"] == c.RepDelLeave.DELETE:
        steps.append(c.remove_urls)
    if cfg["emails"] == c.RepDelLeave.REPLACE:
        steps.append(c.replace_emails)
    elif cfg["emails"] == c.RepDelLeave.DELETE:
        steps.append(c.remove_emails)
    if cfg["normalize_whitespace"]:
        steps.append(c.clean_white_space)
    if cfg["lowercase"]:
        steps.append(c.to_lower)
    if cfg["expand_contractions"]:
        steps.append(c.expand_contractions)
    if cfg["emoji"] == c.RepDelLeave.REPLACE:
        steps.append(c.replace_emojis)
    elif cfg["emoji"] == c.RepDelLeave.DELETE:
        steps.append(c.remove_emojis)

    def clean(text):
        for step in steps:
            text = step(text)
        return text

    return clean