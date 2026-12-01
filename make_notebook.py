import json

notebook = {
 "cells": [
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install torch transformers datasets accelerate bitsandbytes sentence-transformers llmlingua nltk pandas matplotlib\n",
    "!python -c \"import nltk; nltk.download('punkt_tab')\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": open("/home/harsh/Desktop/MTP/evaluation.py").readlines()
  }
 ],
 "metadata": {
  "accelerator": "GPU"
 },
 "nbformat": 4,
 "nbformat_minor": 5
}

with open("/home/harsh/Desktop/MTP/evaluation.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)
