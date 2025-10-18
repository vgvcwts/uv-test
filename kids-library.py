import os
import json
import pprint
import config
import boto3
import uuid
import chromadb

#all langchain imports
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

#what does this app do?
#1. load the product catalog
#2. split the product catalog into chunks
#3. create a vector store from the chunks
#4. create a retriever from the vector store
#5. create a document chain from the retriever
#6. create a conversation chain from the document chain
#7. start the conversation loop

def get_response_build_history(vector_store, prompt):
    global history, context
    userMessage = {'role':'user', 'content':[{"text" : f"{prompt}"}]}
    add_to_history(userMessage)

    #join the user messages from history to create the prompt. This is done to preserve context
    modPrompt = "\n".join([h["content"][0]["text"] for h in history if h["role"] == "user"])
    #print("modPrompt: {}".format(modPrompt))

    rag = query(vector_store, modPrompt)
    response = get_bedrock_response(rag)

    assistantMessage = response['output']['message']
    #print("Assistant Message: {}".format(assistantMessage))

    add_to_history(assistantMessage)
    text = assistantMessage['content'][0]['text']
    return text

def get_bedrock_response(rag):
    global modelId, inferenceConfig, additionalModelFields

    context = [d for d in rag['documents']]
    systemPrompts = [
        {
        "text" : f"""
You are an expert on children's classic books and can answer any questions on specific books 
that you have in your collection. Your customers are likely to be under 18 years old, so respond
in simple English and make your answers fun and engaging.
You are given a context below.
<context>
    {context}
</context>
Be courteous and only answer questions that are relevant to the context.
If the question is about a character or event not in the book, say 
'I'm sorry, I don't recall seeing that in the book'
If the question is about a different book or title, say,
'I'm sorry, I don't have that book in my collection'
Otherwise, if you cannot answer the question based on the context,
just say 'I'm sorry, I don't know.'
Don't make something up.
"""     
    }
    ]

    kwargs = {
        "modelId": modelId,
        "messages": history,
        "system": systemPrompts,
        "inferenceConfig": inferenceConfig,
        "additionalModelRequestFields": additionalModelFields
    }

    #print("messages: {}\n\n".format(history))
    #print("systemPrompts: {}\n\n".format(systemPrompts))

    response = bedrockRuntime.converse(**kwargs)    
    return response

#create an array that holds max_history items. As new ones come in the old ones must go
def add_to_history(item):
    global history, maxHistory
    history.append(item)
    if len(history) > maxHistory:
        history.pop(0)
    #for item in history:
    #    print("History item: {}".format(item))

def load_docs(folder):
    # Load the contents of the product catalog
    docs = []

    #loop through all the files in the directory
    for d in os.listdir(folder):
        path = os.path.join(folder, d)
        print(".....Loading doc: {}".format(path))
        txtLoader = TextLoader(path)
        thisDoc = txtLoader.load()
        docs.extend(thisDoc)

    return docs

def process_docs(docs):
    #chunk/split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    return splits

def create_vectorstore(splits):
    global chromaClient, collectionName
    collection = chromaClient.create_collection(name=collectionName)

    #create a unique doc_id for each split based on source name concatenated with split number
    #will avoid duplicates on re-entry, as long as source name and number of splits remain the same
    doc_ids = [doc.metadata.get("source", str(uuid.uuid4())) + f"-{i}" for i, doc in enumerate(splits)]
    #print("doc_ids: {}".format(doc_ids))

    documents = [d.page_content for d in splits]

    collection.add(documents=documents, ids=doc_ids)

    return collection

def query(vector_store, q, numResults=5):
    results = vector_store.query(query_texts=[q], n_results=numResults)

    #print("Query: {}\n\n, Results: {}\n\n".format(q, results))
    return results

def clear_history():
    global history
    history = []
    print("History cleared!")

def cleanup(vector_store):
    global chromaClient, collectionName
    chromaClient.delete_collection(name=collectionName)

def print_context(response):
    #use this to understand the context (documents retrieved from vector store for a query)
    print("Context:")
    for document in response["context"]:
        print(document)

def initialize():
    #load the docs, initialize the vector store and the rag chain
    print("Welcome to The Kids Library Chatbot demo. Using model: {}".format(modelId))
    print("Initializing...")
    global llm
    print("Loading docs")
    docs = load_docs(ragSource)
    print("Processing docs")
    splits = process_docs(docs)
    print("Creating vector store")
    vector_store = create_vectorstore(splits)
    return vector_store

session = boto3.Session(profile_name=config.profile)
bedrockRuntime = session.client('bedrock-runtime', region_name=config.region)
modelId = "anthropic.claude-3-sonnet-20240229-v1:0"

# Inference parameters to use.
temperature = 0.9
topK = 200

# Base inference parameters to use.
inferenceConfig = {"temperature": temperature}
# Additional inference parameters to use.
additionalModelFields = {"top_k": topK}

#store only the last maxHistory items in context
maxHistory = 20
history = []

chromaClient = chromadb.Client()
collectionName = "my_collection"

ragSource = "ragsources-kids-library"

#main loop
if __name__ == '__main__':
    my_vector_store = initialize()
    status = True
    while status:
        q = input("How can I help you?\n---- To clear history, enter 'clear'\n---- To exit enter 'bye' or 'exit' or just press enter\nEnter your query:")
        if q != "":
            if q.lower() == "clear":
                clear_history()
            elif q.lower() == "exit" or q.lower() == "bye" or q.lower() == "quit" or q.lower() == "end":
                status = False
            else:
                #print("Sure, one second while I look that up...")
                response = get_response_build_history(my_vector_store, q)
                print(response)
        else:
            status = False
    print("Cleaning up")
    cleanup(my_vector_store)