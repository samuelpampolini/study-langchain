from llm_factory import get_llm
from pydantic import BaseModel, Field

class RecipeCard(BaseModel):
    dish_name: str = Field(description="Name of the dish")
    prep_minutes: int = Field(description="Time for the preparation in minutes")
    ingredients: list[str] = Field(description="List of ingredients")

llm = get_llm()
structured_llm = llm.with_structured_output(RecipeCard)
result:RecipeCard = structured_llm.invoke("Give me a simple scrambled eggs recipe")

print(result.dish_name)
print(len(result.ingredients))

print(result)
