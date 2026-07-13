from abc import ABC, abstractmethod
from tokenizer import Tokenizer
from pricing import PricingPlan
from exceptions import InvalidPromptError
from enum import Enum


class ModelType(Enum):
    CHAT = "chat"
    EMBEDDING = "embedding"

class LanguageModel(ABC):

    total_models = 0 

    def __init__(self , model_name , provider , max_tokens , temperature , pricing_plan , model_type):
        self.model_name =  model_name
        self.provider = provider
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.pricing_plan = pricing_plan
        self.__is_active = True
        self.model_type = model_type
        self.tokenizer = Tokenizer()
        LanguageModel.total_models += 1


    @property
    def is_active(self):
        return self.__is_active

    @is_active.setter
    def is_active(self, value):
        if not isinstance(value, bool):
            raise TypeError("is_active must be a boolean.")
        
        self.__is_active = value

    @abstractmethod
    def generate_response(self , prompt):
        pass
    
    def display_info(self):
        return f"""Model Name: {self.model_name}
            Provider: {self.provider}
            Maximum Tokens: {self.max_tokens}
            Temperature: {self.temperature}"""
    
    @classmethod
    def get_total_models(cls):
        return f"Number of models: {cls.total_models}"

    @staticmethod
    def validate_temperature(temperature):
        return 0.0 <= temperature <= 2.0
    
    @property
    def temperature(self):
        return self.__temperature
    
    @temperature.setter
    def temperature(self, value):
        val = LanguageModel.validate_temperature(value)
        if val:
            self.__temperature =  value
        else :
            raise ValueError("Temperature must be between 0 and 2.")  
        

    def calculate_request_cost(self, prompt):
        num_tokens = self.tokenizer.count_tokens(prompt)
        cost = self.pricing_plan.calculate_cost(num_tokens)
        return cost
    


class LoggingMixin:
    def log(self, message):
        print(f"[LOG] {message}")




class GPTModel(LanguageModel , LoggingMixin):
    def __init__(self , model_name , provider , max_tokens , temperature , api_key  , pricing_plan ):
        super().__init__(model_name , provider , max_tokens , temperature,pricing_plan ,  ModelType.CHAT)
        self.api_key = api_key

    def generate_response(self , prompt):

        if not isinstance(prompt, str):
            raise InvalidPromptError("Prompt must be a string.")

        if prompt.strip() == "":
            raise InvalidPromptError("Prompt cannot be empty.")

        self.log(f"Sending request to {self.model_name}")

        num_tokens = self.tokenizer.count_tokens(prompt)

        return f"GPT API response to: {prompt}\nInput tokens: {num_tokens}"
    

    def __str__(self):
        return "GPT-Model by OpenAI"

    def __repr__(self):
        return f"GPTModel(model_name={self.model_name!r}, provider={self.provider!r})"
    
    def __len__(self):
        return self.max_tokens
    
    def __eq__(self, other):
        if not isinstance(other, LanguageModel):
            return NotImplemented

        return self.model_name == other.model_name and self.provider == other.provider
        

class LlamaModel(LanguageModel  , LoggingMixin):
    def __init__(self , model_name , provider , max_tokens , temperature , model_path , quantization , pricing_plan):
        super().__init__(model_name , provider , max_tokens , temperature , pricing_plan ,  ModelType.CHAT)
        self.model_path = model_path
        self.quantization = quantization

    def generate_response(self , prompt):

        if not isinstance(prompt, str):
            raise InvalidPromptError("Prompt must be a string.")

        if prompt.strip() == "":
            raise InvalidPromptError("Prompt cannot be empty.")

        self.log(f"Sending request to {self.model_name}")

        num_tokens = self.tokenizer.count_tokens(prompt)

        return f"Local Llama response to: {prompt}\nInput tokens: {num_tokens}"
    
    def __str__(self):
        return "Llama by Ollama"

    def __repr__(self):
        return f"LlamaModel(model_name={self.model_name!r}, provider={self.provider!r})"
    
    def __len__(self):
        return self.max_tokens
    
    def __eq__(self, other):
        if not isinstance(other, LanguageModel):
            return NotImplemented

        return self.model_name == other.model_name and self.provider == other.provider


class EmbeddingModel(LanguageModel):
    def __init__(self,model_name,provider,max_tokens,temperature,pricing_plan):
        super().__init__(model_name,provider,max_tokens,temperature,pricing_plan,ModelType.EMBEDDING)

    def generate_response(self, prompt):
        if not isinstance(prompt, str):
            raise InvalidPromptError("Prompt must be a string.")

        if prompt.strip() == "":
            raise InvalidPromptError("Prompt cannot be empty.")

        return [0.12, 0.45, 0.88, 0.31]
