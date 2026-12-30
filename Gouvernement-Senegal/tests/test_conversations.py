from app.services.conversations import ConversationStore


def test_store_historique_par_conversation():
    store = ConversationStore(max_conversations=2, ttl_seconds=60, max_turns=2)
    conv_id = store.new_id()
    store.append(conv_id, "q1", "r1")
    store.append(conv_id, "q2", "r2")
    assert store.get_history(conv_id) == [("user", "q1"), ("assistant", "r1"), ("user", "q2"), ("assistant", "r2")]

    # max_turns=2 → les tours les plus anciens sont évincés
    store.append(conv_id, "q3", "r3")
    assert store.get_history(conv_id) == [("user", "q2"), ("assistant", "r2"), ("user", "q3"), ("assistant", "r3")]


def test_store_conversation_inconnue_ou_vide():
    store = ConversationStore()
    assert store.get_history(None) == []
    assert store.get_history("inconnue") == []


def test_store_eviction_capacite():
    store = ConversationStore(max_conversations=2, ttl_seconds=60, max_turns=2)
    store.append("a", "q", "r")
    store.append("b", "q", "r")
    store.append("c", "q", "r")
    assert store.get_history("a") == []
    assert store.get_history("b") != []
    assert store.get_history("c") != []


def test_store_expiration_ttl():
    store = ConversationStore(max_conversations=2, ttl_seconds=0, max_turns=2)
    store.append("a", "q", "r")
    assert store.get_history("a") == []
