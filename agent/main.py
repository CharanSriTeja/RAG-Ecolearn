# main.py

from agent.graph import rag_graph

def ask_question(question: str):

    initial_state = {
        "user_id": "test_user",
        "conversation_id": "test_conversation",
        "question": question,
        "chat_history": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "context": "",
        "sources": [],
        "answer": ""
    }

    result = rag_graph.invoke(initial_state)

    return result


if __name__ == "__main__":

    question = input("Ask EcoLearn: ")

    result = ask_question(question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(source)