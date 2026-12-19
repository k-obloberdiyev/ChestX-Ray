from typing import Dict, Any, List, Optional
from backend.core.rag.vector_store import get_vector_store, named_diseases
from backend.core.rag.qwen_llm import generate_qwen_response


LLM_SAFETY_NOTICE = {
    "uz": "⚠️ *AI tomonidan yaratilgan matn. Har qanday dori va doza shifokor tomonidan rasmiy protokol bo'yicha tekshirilishi shart.*",
    "ru": "⚠️ *Текст сгенерирован ИИ. Любые препараты и дозировки должны быть проверены врачом по официальному протоколу.*",
    "en": "⚠️ *AI-generated text. Any drug or dose must be verified by a physician against the official protocol.*",
}


NO_PROTOCOL = {
    "uz": ("Bu savol bo'yicha bazada protokol topilmadi, shuning uchun tavsiya berilmaydi.\n\n"
           "Bazada quyidagilar bor: pnevmoniya, pnevmotoraks, o'pka shishi, atelektaz, plevral efuziya, SOO'K. "
           "Savolda kasallik nomini yozing yoki rasmiy protokolga murojaat qiling."),
    "ru": ("По этому вопросу в базе нет протокола, поэтому рекомендация не даётся.\n\n"
           "В базе есть: пневмония, пневмоторакс, отёк лёгких, ателектаз, плевральный выпот, ХОБЛ. "
           "Укажите в вопросе название заболевания или обратитесь к официальному протоколу."),
    "en": ("The protocol base has nothing on this question, so no recommendation is given.\n\n"
           "It covers pneumonia, pneumothorax, pulmonary edema, atelectasis, pleural effusion and COPD. "
           "Name the disease in your question, or consult the official protocol."),
}


def query_rag_assistant(
    patient_id: str,
    diagnosis: str,
    user_message: str,
    lang: str = "uz"
) -> Dict[str, Any]:
    """
    RAG Query Assistant for Doctors & Clinicians using Qwen LLM + SSV protocols.
    Retrieves matching SSV protocols from local vector store and synthesizes grounded answer via Qwen.
    """
    vector_store = get_vector_store()
    # A disease named in the question is what the doctor is asking about, whatever this patient has
    search_query = user_message if named_diseases(user_message) else f"{diagnosis} {user_message}"
    matched_results = vector_store.search(search_query, top_k=2, lang=lang)

    context_chunks = []
    protocol_citations = []

    for doc, score in matched_results:
        protocol_citations.append({
            "protocol_id": doc.get("id"),
            "disease": doc.get("disease"),
            "similarity_score": round(score, 3)
        })

        if lang == "ru":
            context_chunks.append(f"📌 {doc.get('title_ru')}:\n{doc.get('content_ru')}")
        elif lang == "en":
            context_chunks.append(f"📌 {doc.get('title_en')}:\n{doc.get('content_en')}")
        else:
            context_chunks.append(f"📌 {doc.get('title_uz')}:\n{doc.get('content_uz')}")

    # Pass context + prompt to Qwen LLM. Without a protocol it could only answer from memory, so it is not asked.
    qwen_res = generate_qwen_response(
        user_query=user_message,
        context_chunks=context_chunks,
        diagnosis=diagnosis,
        lang=lang
    ) if context_chunks else {"status": "no_protocol"}

    if qwen_res["status"] == "success" and qwen_res.get("text"):
        # LLM text can still be wrong even when grounded, so it always carries the physician-verification notice
        reply = qwen_res["text"] + "\n\n" + LLM_SAFETY_NOTICE.get(lang, LLM_SAFETY_NOTICE["uz"])
        model_source = qwen_res["source"]
    elif context_chunks:
        model_source = "Local Vector RAG Engine"
        context_str = "\n\n".join(context_chunks)
        if lang == "ru":
            reply = (
                f"### 📋 Найдено в базе протоколов:\n\n"
                f"{context_str}\n\n"
                f"### 🚨 Важное Замечание:\n"
                f"• Назначение и коррекция лекарственных средств подлежат обязательной верификации врачом-пульмонологом."
            )
        elif lang == "en":
            reply = (
                f"### 📋 Found in the protocol base:\n\n"
                f"{context_str}\n\n"
                f"### 🚨 Important Notice:\n"
                f"• All medication regimens and dosage adjustments require attending physician confirmation."
            )
        else:
            reply = (
                f"### 📋 Protokollar bazasidan topildi:\n\n"
                f"{context_str}\n\n"
                f"### 🚨 Muhim Eslatma:\n"
                f"• Barcha dori-darmon tayinlovlari va dozalash sxemalari vrach-pulmonolog ko'rigi orqali tasdiqlanishi shart."
            )
    else:
        model_source = "Local Vector RAG Engine"
        reply = NO_PROTOCOL.get(lang, NO_PROTOCOL["uz"])

    return {
        "message": reply,
        "is_rag_grounded": len(context_chunks) > 0,
        "citations": protocol_citations,
        "source": model_source
    }


def build_rag_report(
    diagnosis: str,
    probability: float,
    raw_scores: List[Dict[str, Any]],
    lang: str = "uz"
) -> Dict[str, Any]:
    """
    RAG-driven diagnostic report builder grounding findings in SSV guidelines.
    """
    vector_store = get_vector_store()
    results = vector_store.search(diagnosis, top_k=1, lang=lang)

    protocol_info = results[0][0] if results else None

    if protocol_info:
        if lang == "ru":
            guideline = protocol_info.get("content_ru")
        elif lang == "en":
            guideline = protocol_info.get("content_en")
        else:
            guideline = protocol_info.get("content_uz")
    else:
        guideline = "Ambulator kuzatuv va shifokor ko'rigi tavsiya etiladi."

    return {
        "diagnosis": diagnosis,
        "probability": probability,
        "clinical_guideline": guideline,
        "protocol_id": protocol_info.get("id") if protocol_info else None
    }
