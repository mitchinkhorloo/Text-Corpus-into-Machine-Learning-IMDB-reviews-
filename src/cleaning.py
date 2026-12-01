import ftfy, re, contractions, emoji
from bs4 import BeautifulSoup
from enum import Enum

class RepDelLeave(Enum) :
    REPLACE = 0 # replaces with a token, <URL> or <EMAIL> ; the default
    DELETE = 1
    LEAVE_ALONE = 2
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+") #regex for emails
URL_RE = re.compile(r"(?:https?://|www\.)[^\s]+?(?=[.,;:!?)\]]*(?:\s|$))", re.IGNORECASE)
REPEATED_CHARS_RE = re.compile(r"([a-zA-Z])\1{2,}")

# fixes unicode translation mistakes, like mojibake
def fix_unicode(text) -> str:
    return ftfy.fix_text(text)
# strips unconverted html
def strip_html(text) -> str:
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return text 

# Remove instances of emails caught by regex
def remove_emails(text: str, conf: RepDelLeave) -> str:
    return EMAIL_RE.sub("", text)
# Replace instances of emails caught by regex with <EMAIL>
def replace_emails(text: str, conf: RepDelLeave) -> str:
    return EMAIL_RE.sub("<EMAIL>", text)
def remove_urls(text: str, conf: RepDelLeave) -> str:
    return URL_RE.sub("", text)
def replace_urls(text: str, conf: RepDelLeave) -> str:
    return URL_RE.sub("<URL>", text)

def to_lower(text) -> str:
    return text.lower()

def clean_white_space(text: str):
    return " ".join(text.split())

# Expands contractions, like don't => do not, wanna => want to 
def expand_contractions(text) -> str:
    return contractions.fix(text)

def remove_emojis(text)->str:
    return emoji.replace_emoji(text, "")
# replace emojis with their textual equivalent
def replace_emojis(text) -> str:
    return emoji.demojize(text)

def collapse_repeats(text) -> str:
    return REPEATED_CHARS_RE.sub(r"\1\1", text)