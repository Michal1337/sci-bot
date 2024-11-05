import json
import os
import re
from tqdm.contrib import tzip
from typing import List, Dict, Tuple, Callable
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from pathlib import Path

# General funtions


def add_dot(text: str) -> str:
    """
    Adds "." at the end of texts if it is not already there.
    """
    if text == "" or text[-1] != ".":
        text += "."
    return text


def parse_dcs_json(
    input_dir: str, metadata_keys: List[str], preproc_func: Callable
) -> Tuple[List[str], List[Dict]]:
    """
    Checking provided directory for dcs json files and parsing them for better load into LangChain
    Input:
        input_dir (str) : Directory to load files from
        metadata_keys (List) : List of keys to use as the metadata of documents
        preproc_func (function) : Function used to preporcess the text
    """
    # listing files and directories in input_dir
    files = os.listdir(input_dir)
    # filtering to list only files
    files = [f for f in files if os.path.isfile(input_dir + "/" + f)]

    texts, metadatas = [], []
    for file in files:
        org_json = json.loads(Path(input_dir + "/" + file).read_text())

        try:
            text = preproc_func(org_json)
        except:
            text = preproc_func(org_json, metadata_keys)
        texts.append(text)

        metadata = {}
        for key in org_json.keys():
            if key in metadata_keys:
                metadata.update({key: org_json[key]})
        metadatas.append(metadata)
    return texts, metadatas


def parse_dcs_json_2page(
    input_dir: str, metadata_keys: List[str], summary: bool = False
) -> Tuple[List[str], List[Dict]]:
    """
    Checking provided directory for dcs json files and parsing them for better load into LangChain
    Input:
        input_dir (str) : Directory to load files from
        metadata_keys (List) : List of keys to use as the metadata of documents
    """
    # listing files and directories in input_dir
    files = os.listdir(input_dir)
    # filtering to list only files
    files = [f for f in files if os.path.isfile(input_dir + "/" + f)]

    texts, metadatas = [], []
    for file in files:
        org_json = json.loads(Path(input_dir + "/" + file).read_text())

        text_title = preproc_text(org_json["Title"])
        text_rest = (
            preproc_json15_no_title(org_json)
            if not summary
            else preproc_text(org_json["summary"])
        )

        texts.append(text_title)
        texts.append(text_rest)
        metadata = {}
        for key in org_json.keys():
            if key in metadata_keys:
                metadata.update({key: org_json[key]})
        metadatas.append(metadata)
        metadatas.append(metadata)
    return texts, metadatas


# Preprocessing functions
# Version 1.0
def preproc_json1(org_json: Dict, metadata_keys: List) -> str:
    tmp = {}
    for key in org_json.keys():
        if key not in metadata_keys:
            tmp.update({key: org_json[key]})
    text = str(tmp)
    return text


# Version 1.5
def preproc_json15(org_json: Dict) -> str:
    title = org_json["Title"]
    title = add_dot(title)

    purpose = org_json["Purpose"]
    purpose = add_dot(purpose)

    regions = ", ".join(org_json["Region List"])
    regions = add_dot(regions)

    countries = ", ".join(org_json["Country List"])
    countries = add_dot(countries)

    data_extraction = org_json["Data Extraction Conditions"]
    data_extraction = add_dot(data_extraction)

    requested_data = org_json["List of Data You Request and Other Criteria"]
    requested_data = add_dot(requested_data)

    details = org_json["Requestor's Note and Other Request Details"]
    details = add_dot(details)

    comments = org_json["Previous Reviewer Comments"]
    comments = add_dot(comments)

    text = f"TITLE: {title} PURPOSE: {purpose} REGIONS: {regions} COUNTRIES: {countries} DATA EXTRACTION CONDITIONS: {data_extraction} LIST OF REQUESTED DATA AND OTHER CRITERIA: {requested_data} REQUESTOR'S NOTE AND OTHER REQUEST DETAILS: {details} PREVIOUS REVIEWER COMMENTS: {comments}"

    pattern = r"[^a-zA-Z0-9.\s-]"
    text = re.sub(pattern, "", text)

    return text


# Version 1.5 without title (for 2-page split)
def preproc_json15_no_title(org_json: Dict) -> str:
    purpose = org_json["Purpose"]
    purpose = add_dot(purpose)

    regions = ", ".join(org_json["Region List"])
    regions = add_dot(regions)

    countries = ", ".join(org_json["Country List"])
    countries = add_dot(countries)

    data_extraction = org_json["Data Extraction Conditions"]
    data_extraction = add_dot(data_extraction)

    requested_data = org_json["List of Data You Request and Other Criteria"]
    requested_data = add_dot(requested_data)

    details = org_json["Requestor's Note and Other Request Details"]
    details = add_dot(details)

    comments = org_json["Previous Reviewer Comments"]
    comments = add_dot(comments)

    text = f"PURPOSE: {purpose} REGIONS: {regions} COUNTRIES: {countries} DATA EXTRACTION CONDITIONS: {data_extraction} LIST OF REQUESTED DATA AND OTHER CRITERIA: {requested_data} REQUESTOR'S NOTE AND OTHER REQUEST DETAILS: {details} PREVIOUS REVIEWER COMMENTS: {comments}"

    pattern = r"[^a-zA-Z0-9.\s-]"
    text = re.sub(pattern, "", text)

    return text


# Version 2.0
def preproc_json2(org_json: Dict) -> str:
    title = org_json["Title"]
    title = add_dot(title)

    purpose = org_json["Purpose"]
    purpose = add_dot(purpose)

    regions = ", ".join(org_json["Region List"])
    regions = add_dot(regions)

    countries = ", ".join(org_json["Country List"])
    countries = add_dot(countries)

    data_extraction = org_json["Data Extraction Conditions"]
    data_extraction = add_dot(data_extraction)

    requested_data = org_json["List of Data You Request and Other Criteria"]
    requested_data = add_dot(requested_data)

    details = org_json["Requestor's Note and Other Request Details"]
    details = add_dot(details)

    comments = org_json["Previous Reviewer Comments"]
    comments = add_dot(comments)

    text = f"TITLE: {title} PURPOSE: {purpose} REGIONS: {regions} COUNTRIES: {countries} DATA EXTRACTION CONDITIONS: {data_extraction} LIST OF REQUESTED DATA AND OTHER CRITERIA: {requested_data} REQUESTOR'S NOTE AND OTHER REQUEST DETAILS: {details} PREVIOUS REVIEWER COMMENTS: {comments}"

    stop_words = stopwords.words("english")

    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [tok for tok in tokens if tok not in stop_words]
    text = " ".join(tokens)

    return text


# Version 3.0
def preproc_json3(org_json: Dict) -> str:
    components = []

    title = org_json["Title"]
    if len(title) > 0:
        title = add_dot(title)
        title = "TITLE: " + title
        components.append(title)

    purpose = org_json["Purpose"]
    if len(purpose) > 0:
        purpose = add_dot(purpose)
        purpose = "PURPOSE: " + purpose
        components.append(purpose)

    regions = ", ".join(org_json["Region List"])
    if len(regions) > 0:
        regions = add_dot(regions)
        regions = "REGIONS: " + regions
        components.append(regions)

    countries = ", ".join(org_json["Country List"])
    if len(countries) > 0:
        countries = add_dot(countries)
        countries = "COUNTRIES: " + countries
        components.append(countries)

    data_extraction = org_json["Data Extraction Conditions"]
    if len(data_extraction) > 0:
        data_extraction = add_dot(data_extraction)
        data_extraction = "DATA EXTRACTION CONDITIONS: " + data_extraction
        components.append(data_extraction)

    requested_data = org_json["List of Data You Request and Other Criteria"]
    if len(requested_data) > 0:
        requested_data = add_dot(requested_data)
        requested_data = "LIST OF REQUESTED DATA AND OTHER CRITERIA: " + requested_data
        components.append(requested_data)

    details = org_json["Requestor's Note and Other Request Details"]
    if (
        len(details) > 0
        and details != "NO DATA IN THIS FIELD "
        and details != "None"
        and details != "NA"
    ):
        details = add_dot(details)
        details = "REQUESTOR'S NOTE AND OTHER REQUEST DETAILS: " + details
        components.append(details)

    comments = org_json["Previous Reviewer Comments"]
    if len(comments) > 0 and comments != "NO DATA IN THIS FIELD":
        comments = add_dot(comments)
        comments = "PREVIOUS REVIEWER COMMENTS: " + comments
        components.append(comments)

    text = " ".join(components)

    stop_words = stopwords.words("english")

    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [tok for tok in tokens if tok not in stop_words]
    text = " ".join(tokens)

    return text


# Preprocessing functions for summary
# Version 1.0
def preproc_json_summary_v1(org_json: Dict) -> str:
    text = org_json["summary"]
    return text


# Version 1.5
def preproc_json_summary_v15(org_json: Dict) -> str:
    text = org_json["summary"]
    pattern = r"[^a-zA-Z0-9.\s-]"
    text = re.sub(pattern, "", text)
    return text


# Version 2.0
def preproc_json_summary_v2(org_json: Dict) -> str:
    text = org_json["summary"]
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = word_tokenize(text)

    stop_words = stopwords.words("english")
    tokens = [tok for tok in tokens if tok not in stop_words]
    text = " ".join(tokens)
    return text


# Version 4.0
def preproc_json_summary_v4(org_json: Dict) -> str:
    text = org_json["summary"]
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = word_tokenize(text)

    stop_words = stopwords.words("english")
    tokens = [tok for tok in tokens if tok not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens]
    text = " ".join(tokens)

    return text


def preproc_text(text: str) -> str:
    pattern = r"[^a-zA-Z0-9.\s-]"
    text = re.sub(pattern, "", text)
    return text
