from abc import ABC, abstractmethod

class BaseLLMProvider(ABC):
    """
    Common interface for all GenBot LLM providers.
    """

    @abstractmethod
    async def generate_response(
        self,
        messages:list[dict],
        model:str,
        api_key:str
    )->str:
        """
        Generate an AI response using the selected provider.
        
        messages:
        converstation messages containting role and content.
        
        model:
        Model identifier selected by the user.
        
        api_key:
        API key belonging to the selected provider.
        """