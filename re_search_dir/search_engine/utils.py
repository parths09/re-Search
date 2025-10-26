import pandas as pd
import os


data = pd.read_csv("arXiv-DataFrame.csv",index_col=0)
data_cs = data[data["Primary Category"].apply(lambda x:x[:2])=="cs"]

def get_docs_dict(directory:str="preprocessed_docs",df = data_cs):
    doc_list = []
    for filename in os.listdir(directory):
        with open(f"{directory}/{filename}",'r') as f:
            doc_body = f.read()
        filename = filename.replace('_','/')[:-4]
        doc_series = df.loc[df["id"]==filename].iloc[0]
        doc_dict = {'id':filename,'title':doc_series['Title'],'author':doc_series["Author"],'abstract':doc_series["Summary"],'body':doc_body,'link':doc_series["Link"]}
        doc_list.append(doc_dict)
    return doc_list