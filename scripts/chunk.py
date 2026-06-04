from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("output.txt", "r", encoding="utf-8") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))

print("\nFIRST CHUNK:\n")
print(chunks[0])