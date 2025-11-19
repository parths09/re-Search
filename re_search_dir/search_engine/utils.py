from typing import Optional
import pandas as pd
import os
from tqdm import tqdm

def get_docs_dict(directory:str="preprocessed_docs",df: Optional[pd.DataFrame]=None,max_docs:int=None):
    if df is None:
        #check path exists
        if not os.path.exists("../arXiv-DataFrame.csv"):
            raise Exception("arXiv-DataFrame.csv not found in parent directory")
        
        data = pd.read_csv("../arXiv-DataFrame.csv",index_col=0)
        data_cs = data[data["Primary Category"].apply(lambda x:x[:2])=="cs"]
        df = data_cs
        
    doc_list = []
    if(max_docs==None):
        max_docs = len(os.listdir(directory))
    all_files =list(os.listdir(directory))[:max_docs]

    total_files = len(all_files)
    for  filename in tqdm(all_files, desc="Loading documents",unit='files', total=total_files):
        with open(f"{directory}/{filename}",'r') as f:
            doc_body = f.read()
        filename = filename.replace('_','/')[:-4]
        doc_series = df.loc[df["id"]==filename].iloc[0]
        doc_dict = {'id':filename,'title':doc_series['Title'],'author':doc_series["Author"],'abstract':doc_series["Summary"],'body':doc_body,'link':doc_series["Link"]}
        doc_list.append(doc_dict)
    print()
    return doc_list