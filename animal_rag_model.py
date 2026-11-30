# %%
from langchain_text_splitters import RecursiveCharacterTextSplitter as rcs

# %%
from langchain_huggingface import HuggingFaceEmbeddings as hue

# %%
from langchain_community.vectorstores import Chroma 

# %%
from langchain_classic.chains import RetrievalQA

# %%
from langchain_google_genai import ChatGoogleGenerativeAI

# %%
from dotenv import load_dotenv

# %%
import os

# %%
load_dotenv()
api_key = os.getenv("API_Key")

# %%
os.environ["GOOGLE_API_KEY"] = api_key

# %%
content = document = """
An animal is a living thing that eats food, moves around, and grows. Animals are not 
plants. Plants make their own food from sunlight, but animals must eat plants or other 
animals to live. There are millions of kinds of animals in the world. We can put them 
into two big groups: animals with a backbone and animals without a backbone.

Animals with a backbone are called vertebrates. There are five main kinds: mammals, 
birds, reptiles, amphibians, and fish. Animals without a backbone are called 
invertebrates. Most animals in the world are invertebrates. Insects, spiders, worms, 
and snails are all invertebrates.

Mammals are animals that have hair or fur on their body. Mother mammals feed their 
babies with milk. Cows, elephants, dogs, and humans are mammals. Most mammals give 
birth to babies instead of laying eggs. The elephant is the biggest animal that lives 
on land.

Birds are animals that have feathers and wings. All birds lay eggs, and many birds 
build nests for their eggs. Most birds can fly, but some birds like penguins and 
ostriches cannot fly. Some birds travel very far every year to find food and warm 
weather.

Reptiles are animals with dry, rough skin. Snakes, lizards, turtles, and crocodiles 
are reptiles. Their body does not make its own heat, so they sit in the sun to get 
warm. Most reptiles lay eggs on land.

Amphibians are animals that live in water and on land. Frogs and toads are amphibians. 
A baby frog is called a tadpole, and it lives in water. When it grows up, it can 
live on land too.

Fish are animals that live only in water. They use gills to breathe and fins to swim. 
Most fish have scales on their body. Sharks, goldfish, and salmon are fish. Fish lay 
eggs in the water.

Insects are small animals with six legs. Many insects have wings. Bees, ants, 
butterflies, and beetles are insects. Bees and ants live together in big groups and 
work as a team.
"""

# %%
txt_splitter = rcs(chunk_size = 450,
                   chunk_overlap = 80,
                   length_function = len,
                   separators = ["\n\n", "\n", ". ", " "])

# %%
chunks = txt_splitter.split_text(content)

# %%
print(len(chunks))

# %%
print(len(content))

# %%
for i, chunk in enumerate(chunks):
    print(f"\nChunk{i+1}")
    print(chunk)
    print("-"* 30)

# %%
embeddings = hue(model_name ="sentence-transformers/all-MiniLM-L6-v2")

# %%
print('embbedings model loaded :', embeddings.model_name)

# %%
vec_store = Chroma.from_texts(
    texts = chunks,
    embedding = embeddings,
    persist_directory = "./chroma_db"
)

# %%
print(len(embeddings.embed_query('test')))

# %%
q = "what is animal ?"

# %%
res = vec_store.similarity_search(q,k= 2)

# %%
print(res)

# %%
for i , doc in enumerate(res):
    print(f'\nResult {i+ 1}')
    print(doc.page_content)

# %%
llm = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    temperature = 0.5
)

# %%
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type = "stuff",
    retriever = vec_store.as_retriever()
)

# %%
questions = [
    "what is an animal ?",
    "what are the types of animal ?",
    "is the bird is an animal ?"
]

# %%
for que in questions:
    print("\n\nThe Question : ", que.upper())
    ans = qa_chain.invoke(que)
    
    print("\n\nAnswer is :", ans)
    

# %%


# %%



