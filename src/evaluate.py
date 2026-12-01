from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression # Note: logistic regression for discrete values, like imbd scores, and linear for contiinous
from sklearn.metrics import accuracy_score, f1_score


# really cool: Gets the given data frame, and creates a training/test split from it
# Using sklearn, makes a logistic regression model, trains it on the data, and tests it on the test split
# returns a dictionary of handy results
def evaluate(df, text_col, label_col, seed) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df[label_col], 
        test_size=0.2, 
        random_state=seed,
        stratify=df[label_col]
    )

    # can't understand strings, so convert strings to integers
    vec = TfidfVectorizer()
    Xtr = vec.fit_transform(X_train) # fit transform to train the model only on the training data
    Xte = vec.transform(X_test)

    model = LogisticRegression(max_iter=500) # max iter avoids convergence warning (stopping before reaching a usable result, due too like too few iterations)
    model.fit(Xtr, y_train)

    prediction = model.predict(Xte)

    return {
        "accuracy":accuracy_score(y_test, prediction),
        "f1": f1_score(y_test, prediction, average="macro"), # average=macro calcualtes metrics for each label, and find their mean
        "vocab_size": len(vec.vocabulary_),
        "n_doc": len(df)
    }


