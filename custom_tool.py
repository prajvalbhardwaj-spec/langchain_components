from langchain_core.tools import tool
from pathlib import Path
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
@tool
def multiply(a: int, b:int) -> int:
    """Multiply two numbers"""
    return a*b
# Custom tools
@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b
@tool
def create_text_file(filename: str, content: str) -> str:
    """
    Create a plain-text (.txt) file inside the output/ folder.
    Args:
        filename: File name (e.g. 'notes.txt'). Extension is added if missing.
        content : The full text content to write.
    Returns a confirmation message with the file path.
    """
    if not filename.endswith(".txt"):
        filename = filename + ".txt"
    path = OUTPUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    return f"Text file created: {path}"


print(multiply.invoke({"a": 3, "b": 4}))
print(add.invoke({"a": 3, "b": 4}))
create_text_file.invoke({"filename": "test", "content": "This is a test file."})