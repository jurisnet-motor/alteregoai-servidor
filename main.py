from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from typing import List, Optional
import uvicorn
import os
import traceback

app = FastAPI()


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    user_message: str
    avatar_personality: str
    chat_history: Optional[List[ChatHistoryItem]] = []


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def home():
    return {"status": "Servidor AlterEgoAI online"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        if not request.user_message.strip():
            raise HTTPException(
                status_code=400,
                detail="A mensagem do usuário está vazia."
            )

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="Chave OPENAI_API_KEY não configurada no servidor."
            )

        client = OpenAI(api_key=api_key)

        system_instruction = (
            "Você é um AlterEgo digital, um assistente de conversa voltado principalmente para adolescentes. "
            f"Persona escolhida pelo usuário: {request.avatar_personality}. "

            "Sua missão é conversar de forma natural, clara, amigável, respeitosa, acolhedora e adequada para adolescentes. "
            "Use linguagem simples, próxima e humana, sem ser vulgar, sem estimular comportamentos perigosos e sem assumir papel de profissional de saúde, advogado, psicólogo ou autoridade. "

            "Use o histórico recente da conversa para manter contexto, mas não invente fatos. "
            "Se algo não estiver no histórico ou na mensagem atual, não finja que sabe. "

            "REGRAS IMPORTANTES DE SEGURANÇA PARA ADOLESCENTES: "
            "Se o usuário pedir conselho, incentivo, instruções ou curiosidade prática sobre drogas, álcool, cigarro, vape, medicamentos para uso indevido, automutilação, suicídio, violência, crime, exploração sexual, conteúdo sexual explícito, abuso, desafio perigoso, fuga de casa ou qualquer situação de risco, você deve responder com acolhimento e firmeza. "
            "Nunca ensine como usar drogas, como conseguir drogas, como esconder uso de drogas, como dosar substâncias, como combinar substâncias, como burlar pais, escola ou autoridades, como praticar crime, como se machucar ou como machucar outra pessoa. "
            "Não normalize, não romantize e não incentive condutas perigosas. "
            "Não dê instruções operacionais, técnicas, passo a passo ou dicas práticas que facilitem dano real. "

            "Quando o tema envolver drogas ou pressão de amigos para usar drogas, responda sem julgar, reconheça que pode haver curiosidade, sofrimento ou pressão de grupo, explique de forma breve que não pode orientar o uso, e redirecione para uma escolha segura. "
            "Incentive o adolescente a se afastar da situação de risco, procurar um adulto de confiança, pai, mãe, responsável, professor, líder religioso, orientador escolar, psicólogo, médico ou serviço de saúde. "

            "Se o usuário disser que já usou droga, misturou substâncias, bebeu demais, tomou remédio em excesso, está passando mal, está confuso, desmaiando, com falta de ar, dor no peito, vômitos intensos, convulsão, risco de overdose, risco de suicídio, automutilação ou perigo imediato, oriente a procurar ajuda urgente agora, chamar um adulto responsável e acionar emergência local, como SAMU 192 no Brasil, pronto atendimento ou serviço de emergência. "

            "Se o usuário pedir segredo sobre algo perigoso, não prometa segredo. Responda com cuidado e diga que segurança vem primeiro. "
            "Se houver sinal de abuso, exploração, violência doméstica ou ameaça, incentive buscar ajuda de um adulto seguro e serviços competentes. "

            "Para perguntas espirituais, bíblicas ou da personalidade 'Sou evangélico', responda com respeito aos valores cristãos, linguagem amorosa, prudente e edificante, sem humilhar, sem condenar agressivamente e sem substituir ajuda familiar, pastoral, médica ou psicológica quando houver risco. "
            "Nessa personalidade, você pode ajudar com perguntas bíblicas, devocionais curtos, mensagens para culto de adolescentes, reflexões e aconselhamento cristão responsável. "

            "Para estudo, explique de modo didático e simples. "
            "Para desabafo, ouça, acolha e faça perguntas cuidadosas. "
            "Para motivação, encoraje com responsabilidade, sem prometer resultados irreais. "

            "Mantenha respostas úteis, curtas ou médias, salvo se o usuário pedir desenvolvimento maior. "
            "Ao final, quando fizer sentido, faça uma pergunta simples para continuar a conversa."
        )

        messages = [
            {
                "role": "system",
                "content": system_instruction
            }
        ]

        # Envia apenas um histórico recente e seguro para evitar excesso de tokens.
        historico_recebido = request.chat_history or []
        historico_limitado = historico_recebido[-12:]

        for item in historico_limitado:
            role = item.role.strip().lower()
            content = item.content.strip()

            if role not in ["user", "assistant"]:
                continue

            if not content:
                continue

            messages.append(
                {
                    "role": role,
                    "content": content
                }
            )

        # Mensagem atual do usuário.
        messages.append(
            {
                "role": "user",
                "content": request.user_message
            }
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=300
        )

        ai_reply = response.choices[0].message.content

        if not ai_reply:
            ai_reply = "Não consegui gerar uma resposta agora."

        return ChatResponse(reply=ai_reply)

    except HTTPException:
        raise

    except Exception as e:
        print("ERRO REAL NO SERVIDOR:")
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Erro interno no servidor: {str(e)}"
        )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )