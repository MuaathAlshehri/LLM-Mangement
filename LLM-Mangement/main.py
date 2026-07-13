from models import (
    GPTModel,
    LlamaModel,
    EmbeddingModel,
    LanguageModel,
    ModelType
)

from pricing import PricingPlan
from manager import ModelManager
from conversation import Conversation
from exceptions import InvalidPromptError


def print_section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():

    # ==========================================================
    # 1. Create pricing plans
    # ==========================================================
    print_section("1. PRICING PLANS")

    standard_plan = PricingPlan(
        plan_name="Standard",
        price_per_1000_tokens=0.02
    )

    local_plan = PricingPlan(
        plan_name="Local",
        price_per_1000_tokens=0.005
    )

    embedding_plan = PricingPlan(
        plan_name="Embedding",
        price_per_1000_tokens=0.01
    )

    print(standard_plan)
    print(local_plan)
    print(embedding_plan)

    print("Cost for 2000 tokens:")
    print(standard_plan.calculate_cost(2000))


    # ==========================================================
    # 2. Create GPT model
    # ==========================================================
    print_section("2. CREATE GPT MODEL")

    gpt = GPTModel(
        model_name="GPT-Model",
        provider="OpenAI",
        max_tokens=4096,
        temperature=0.7,
        api_key="secret-key",
        pricing_plan=standard_plan
    )

    print(gpt.display_info())
    print(f"Model type: {gpt.model_type.value}")
    print(f"Active: {gpt.is_active}")


    # ==========================================================
    # 3. Create Llama model
    # ==========================================================
    print_section("3. CREATE LLAMA MODEL")

    llama = LlamaModel(
        model_name="Llama-Model",
        provider="Local",
        max_tokens=8192,
        temperature=0.5,
        model_path="/models/llama",
        quantization="4-bit",
        pricing_plan=local_plan
    )

    print(llama.display_info())
    print(f"Model type: {llama.model_type.value}")
    print(f"Active: {llama.is_active}")


    # ==========================================================
    # 4. Create Embedding model
    # ==========================================================
    print_section("4. CREATE EMBEDDING MODEL")

    embedding = EmbeddingModel(
        model_name="Embedding-Model",
        provider="Local",
        max_tokens=2048,
        temperature=0.0,
        pricing_plan=embedding_plan
    )

    print(embedding.display_info())
    print(f"Model type: {embedding.model_type.value}")

    vector = embedding.generate_response(
        "Artificial intelligence is powerful"
    )

    print(f"Embedding vector: {vector}")


    # ==========================================================
    # 5. Test total_models class attribute
    # ==========================================================
    print_section("5. TOTAL MODELS")

    print(LanguageModel.get_total_models())


    # ==========================================================
    # 6. Test tokenizer composition
    # ==========================================================
    print_section("6. TOKENIZER")

    prompt = "Artificial intelligence is powerful"

    token_count = gpt.tokenizer.count_tokens(prompt)

    print(f"Prompt: {prompt}")
    print(f"Token count: {token_count}")


    # ==========================================================
    # 7. Test model responses
    # ==========================================================
    print_section("7. GENERATE RESPONSES")

    print(gpt.generate_response(
        "Explain object-oriented programming"
    ))

    print()

    print(llama.generate_response(
        "Explain inheritance in Python"
    ))


    # ==========================================================
    # 8. Test request cost
    # ==========================================================
    print_section("8. REQUEST COST")

    gpt_prompt = "Explain artificial intelligence and machine learning"

    gpt_cost = gpt.calculate_request_cost(gpt_prompt)
    llama_cost = llama.calculate_request_cost(gpt_prompt)

    print(f"Prompt: {gpt_prompt}")
    print(f"GPT request cost: {gpt_cost}")
    print(f"Llama request cost: {llama_cost}")


    # ==========================================================
    # 9. Test temperature property and validation
    # ==========================================================
    print_section("9. TEMPERATURE PROPERTY")

    print(f"Old GPT temperature: {gpt.temperature}")

    gpt.temperature = 1.2

    print(f"New GPT temperature: {gpt.temperature}")

    try:
        gpt.temperature = 4
    except ValueError as error:
        print(f"Temperature error: {error}")


    # ==========================================================
    # 10. Test is_active property
    # ==========================================================
    print_section("10. ACTIVE STATUS")

    print(f"GPT active: {gpt.is_active}")

    gpt.is_active = False
    print(f"GPT after deactivation: {gpt.is_active}")

    gpt.is_active = True
    print(f"GPT after activation: {gpt.is_active}")


    # ==========================================================
    # 11. Test magic methods
    # ==========================================================
    print_section("11. MAGIC METHODS")

    print("__str__:")
    print(gpt)
    print(llama)

    print("\n__repr__:")
    print(repr(gpt))
    print(repr(llama))

    print("\n__len__:")
    print(f"GPT max tokens: {len(gpt)}")
    print(f"Llama max tokens: {len(llama)}")


    # ==========================================================
    # 12. Test __eq__
    # ==========================================================
    print_section("12. MODEL EQUALITY")

    another_gpt = GPTModel(
        model_name="GPT-Model",
        provider="OpenAI",
        max_tokens=2048,
        temperature=0.3,
        api_key="another-key",
        pricing_plan=standard_plan
    )

    print(f"gpt == another_gpt: {gpt == another_gpt}")
    print(f"gpt == llama: {gpt == llama}")


    # ==========================================================
    # 13. Test custom exceptions
    # ==========================================================
    print_section("13. CUSTOM EXCEPTIONS")

    invalid_prompts = [
        "",
        "     ",
        123
    ]

    for invalid_prompt in invalid_prompts:
        try:
            print(gpt.generate_response(invalid_prompt))
        except InvalidPromptError as error:
            print(
                f"Invalid prompt {invalid_prompt!r}: {error}"
            )


    # ==========================================================
    # 14. Create and test ModelManager
    # ==========================================================
    print_section("14. MODEL MANAGER")

    manager = ModelManager()

    manager.add_model(gpt)
    manager.add_model(llama)
    manager.add_model(embedding)

    print("All registered models:")
    manager.list_models()


    # ==========================================================
    # 15. Test get_model
    # ==========================================================
    print_section("15. GET MODEL")

    found_model = manager.get_model("GPT-Model")

    if found_model is not None:
        print(f"Found model: {found_model.model_name}")
        print(f"Provider: {found_model.provider}")
    else:
        print("Model not found.")


    # ==========================================================
    # 16. Test select_model
    # ==========================================================
    print_section("16. SELECT BEST MODEL")

    selected_model = manager.select_model(
        provider="OpenAI",
        required_tokens=2000
    )

    if selected_model is not None:
        print(f"Selected model: {selected_model.model_name}")
    else:
        print("No suitable model was found.")

    gpt.is_active = False

    selected_model = manager.select_model(
        provider="OpenAI",
        required_tokens=2000
    )

    if selected_model is None:
        print("No active OpenAI model was found.")

    gpt.is_active = True


    # ==========================================================
    # 17. Distinguish chat and embedding models
    # ==========================================================
    print_section("17. MODEL TYPES")

    for model in manager.models.values():

        if model.model_type == ModelType.CHAT:
            print(f"{model.model_name}: Chat Model")

        elif model.model_type == ModelType.EMBEDDING:
            print(f"{model.model_name}: Embedding Model")


    # ==========================================================
    # 18. Test Conversation
    # ==========================================================
    print_section("18. CONVERSATION")

    conversation = Conversation(
        conversation_id=1,
        model=gpt
    )

    test_prompts = [
        "Explain object-oriented programming",
        "What is inheritance?",
        "What is abstraction?",
        "Explain composition and aggregation"
    ]

    for test_prompt in test_prompts:
        try:
            response = conversation.send_message(test_prompt)

            print(f"User: {test_prompt}")
            print(f"Assistant: {response}")
            print("-" * 40)

        except InvalidPromptError as error:
            print(f"Conversation error: {error}")


    # ==========================================================
    # 19. Display conversation history
    # ==========================================================
    print_section("19. CONVERSATION HISTORY")

    conversation.display_history()


    # ==========================================================
    # 20. Remove model
    # ==========================================================
    print_section("20. REMOVE MODEL")

    manager.remove_model("Llama-Model")

    print("Models after removing Llama:")
    manager.list_models()


    # ==========================================================
    # 21. Final summary
    # ==========================================================
    print_section("FINAL TEST COMPLETED")

    print("All project components were tested successfully.")


if __name__ == "__main__":
    main()