# llm_question_hint_generator.py
from transformers import pipeline

class QuestionHintGenerator:
    """
    LLM-powered generator that produces syllabus-grounded questions and hints.
    """
    def __init__(self, model_name="distilgpt2", syllabus_path="syllabus.txt"):
        print("🔧 Loading model... this may take a moment.")
        self.generator = pipeline("text-generation", model=model_name)
        try:
            with open(syllabus_path, "r", encoding="utf-8") as f:
                self.syllabus = f.read()
        except FileNotFoundError:
            self.syllabus = "Basic syllabus content placeholder."

    def generate_question(self, topic: str, difficulty: str) -> str:
        prompt = (
            f"Syllabus:\n{self.syllabus}\n\n"
            f"Generate one {difficulty}-level question about {topic} "
            f"that tests conceptual understanding.\nQuestion:"
        )
        output = self.generator(prompt, max_new_tokens=60, num_return_sequences=1)
        return output[0]['generated_text'].split("Question:")[-1].strip()

    def generate_hint(self, topic: str, confusion_type: str) -> str:
        prompt = (
            f"Using this syllabus:\n{self.syllabus}\n\n"
            f"Provide a concise hint for {topic} "
            f"to address confusion due to {confusion_type}.\nHint:"
        )
        output = self.generator(prompt, max_new_tokens=50, num_return_sequences=1)
        return output[0]['generated_text'].split("Hint:")[-1].strip()
