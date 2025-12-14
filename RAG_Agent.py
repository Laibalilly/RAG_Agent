from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel,Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

model= ChatOpenAI()
embedding=OpenAIEmbeddings()
path='C:/Users/z s/Documents/langchain_models/lovestory.pdf'
loader= PyPDFLoader(path)
documents= loader.load()    
pdf_text = "\n".join([doc.page_content for doc in documents])

text_splitter= RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=0)
chunk=text_splitter.split_documents(documents)
vector_Stores= FAISS.from_documents(chunk,embedding)
retriever=vector_Stores.as_retriever(search_kwargs={'k':3})


class PDFupload(BaseModel):
    docs:str= Field(description="please take the text from pdf"),
name:str= Field(description="name of file"),
age:int= Field(description="age in years"),
user_input:str= Field(description="take input from user and search the related information from the pdf"),
sentiment:Literal['positive','negative','neutral']=Field(description="please choose the sentiment")

prompt= PromptTemplate(
template="Answer the question based on the following PDF content:\n\n{docs}\n\nQuestion: {user_input}\nAnswer:",
input_variables=["user_input","docs"]   
)  
question=input('Ask your Query?')
output=StrOutputParser()

chain= prompt|model | output


def retrieve_data(question:str):
    docs= retriever.invoke(question)
    return '\n'.join([doc.page_content for doc in docs])



result= chain.invoke({'user_input':question,'docs':pdf_text})
print(result)