class ConversationMemory:

    def __init__(self, max_messages=10):

        self.max_messages = max_messages
        self.conversations = {}

    # Store a conversation message
    def add_message(self, conversation_id, role, content):

        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        self.conversations[conversation_id].append({
            "role": role,
            "content": content
        })

        # Keep only the latest messages
        self.conversations[conversation_id] = (
            self.conversations[conversation_id][-self.max_messages:]
        )

    # Retrieve conversation history
    def get_history(self, conversation_id):

        return self.conversations.get(conversation_id, [])

    # Clear conversation history
    def clear_history(self, conversation_id):

        if conversation_id in self.conversations:
            del self.conversations[conversation_id]

        return {
            "success": True,
            "message": "Conversation history cleared."
        }


# Create memory instance
conversation_memory = ConversationMemory()