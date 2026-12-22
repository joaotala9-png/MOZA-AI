from datetime import date
import os
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

app = Flask(__name__)

# Limites de segurança para evitar abuso de tokens/memória
MAX_PROMPT_CHARS = 2000
MAX_HISTORY_MESSAGES = 20

# Mapeamento dos nomes exibidos no frontend para os modelos reais da API Gemini
MODEL_MAP = {
    "Gemini 3.8-flash": "gemini-3.5-flash-lite",
    "API oopen source": "Gemini-2.5-flash",
    "Raciocinio profundo": "Gemini-2.5-pro",
    "Deep Think": "Gemini-2.5-pro",
}
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Instruções extras de comportamento quando uma ferramenta do menu está ativa
TOOL_INSTRUCTIONS = {
    "Deep Research": (
        "Atue em modo de pesquisa aprofundada. Estruture a resposta com tópicos claros, "
        "contexto completo, análise detalhada e conclusões objetivas."
    ),
    "Canvas": (
        "Atue em modo Canvas de escrita e programação. Entregue textos ou códigos bem "
        "organizados, completos, prontos para edição e sem rodeios desnecessários,"
        " independentemente do numero de tokens gastos."
    ),
    "Criar Imagens": (
        "O usuário selecionou 'Criar Imagens'. Como este endpoint responde em texto, "
        "ajude criando um prompt visual rico e detalhado pronto para geradores de imagem, "
        "explicando que a geração direta de arquivos de imagem ainda não está ativada."
    ),
    "APP": (
        "O usuário selecionou 'APP'. O objetivo alem de principal "
)
}


def get_gemini_client() -> genai.Client:
    """Inicializa o cliente Gemini usando a variável de ambiente GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("A variável de ambiente GEMINI_API_KEY não está configurada.")
    return genai.Client(api_key=api_key)


def build_contents(history: list, current_message: str) -> list[types.Content]:
    """Converte o histórico enviado pelo frontend para o formato Content do SDK google-genai."""
    contents: list[types.Content] = []

    if isinstance(history, list):
        # Mantém apenas as últimas mensagens para controlar o contexto
        for item in history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = item.get("text")
            if role in ("user", "model") and isinstance(text, str) and text.strip():
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=text.strip())],
                    )
                )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=current_message)],
        )
    )
    return contents


@app.route("/", methods=["GET"])
def index():
    """Serve a interface principal localizada em templates/index.html."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Endpoint simples para monitoramento da hospedagem."""
    return jsonify({"status": "ok"}), 200


@app.route("/api/chat", methods=["POST"])
def chat():
    """Recebe a mensagem, modelo, ferramenta e histórico do frontend e consulta o Gemini."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"erro": "Requisição inválida: envie um JSON válido."}), 400

    message = payload.get("message")
    if not isinstance(message, str):
        message = ""
    message = message.strip()

    attachments = payload.get("attachments") or []
    if not isinstance(attachments, list):
        attachments = []

    if not message and not attachments:
        return jsonify({"erro": "Envie uma mensagem ou anexo antes de continuar."}), 400

    if len(message) > MAX_PROMPT_CHARS:
        return jsonify({
            "erro": f"A mensagem excede o limite de {MAX_PROMPT_CHARS} caracteres."
        }), 400

    # Resolve o modelo escolhido no dropdown do frontend
    selected_model_label = str(payload.get("model") or "").strip()
    gemini_model = MODEL_MAP.get(selected_model_label, DEFAULT_MODEL)

    # Monta instrução de sistema conforme ferramenta selecionada (Deep Research, Canvas, etc.)
    active_tool = payload.get("tool")
    system_instruction = (
        "Você é um assistente de IA prestativo, claro e objetivo. Responda em português do Brasil "
        "salvo se o usuário pedir outro idioma, responda sempre com informação atualizada de acordo com o dia."
    )
    if isinstance(active_tool, str) and active_tool in TOOL_INSTRUCTIONS:
        system_instruction += f"\n\nModo ativo ({active_tool}): {TOOL_INSTRUCTIONS[active_tool]}"

    # Se houver nomes de anexos enviados, informa ao modelo no contexto textual
    final_user_prompt = message
    clean_names = [str(name) for name in attachments if isinstance(name, str) and name.strip()]
    if clean_names:
        anexos_txt = ", ".join(clean_names)
        final_user_prompt = (
            f"[Arquivos anexados pelo usuário: {anexos_txt}]\n{message}"
            if message
            else f"[Arquivos anexados pelo usuário: {anexos_txt}]"
        )

    history = payload.get("history") or []

    try:
        client = get_gemini_client()
        contents = build_contents(history, final_user_prompt)

        response = client.models.generate_content(
            model=gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                date=date.today(),
            ),
        )

        reply_text = (response.text or "").strip()
        if not reply_text:
            return jsonify({"erro": "O Gemini não retornou texto para esta solicitação."}), 502

        return jsonify({
            "reply": reply_text,
            "model_used": gemini_model,
        }), 200

    except RuntimeError as exc:
        app.logger.error("Erro de configuração: %s", exc)
        return jsonify({"erro": "Chave GEMINI_API_KEY não configurada no servidor."}), 500

    except genai_errors.APIError as exc:
        status_code = getattr(exc, "code", 502) or 502
        app.logger.warning("Erro da API Gemini (%s): %s", status_code, exc)
        if status_code == 429:
            return jsonify({
                "erro": "Limite de requisições da API Gemini atingido. Aguarde alguns segundos e tente novamente."
            }), 429
        if status_code in (400, 401, 403):
            return jsonify({
                "erro": "Falha de autenticação ou permissão na API Gemini. Verifique sua GEMINI_API_KEY."
            }), 502
        return jsonify({"erro": "Erro ao comunicar com a API do Gemini."}), 502

    except Exception as exc:
        app.logger.exception("Erro inesperado em /api/chat: %s", exc)
        return jsonify({"erro": "Erro interno no servidor ao processar sua mensagem."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)from datetime import date
import os
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

app = Flask(__name__)

# Limites de segurança para evitar abuso de tokens/memória
MAX_PROMPT_CHARS = 2000
MAX_HISTORY_MESSAGES = 20

# Mapeamento dos nomes exibidos no frontend para os modelos reais da API Gemini
MODEL_MAP = {
    "Gemini 3.8-flash": "gemini-3.5-flash-lite",
    "API oopen source": "Gemini-2.5-flash",
    "Raciocinio profundo": "Gemini-2.5-pro",
    "Deep Think": "Gemini-2.5-pro",
}
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Instruções extras de comportamento quando uma ferramenta do menu está ativa
TOOL_INSTRUCTIONS = {
    "Deep Research": (
        "Atue em modo de pesquisa aprofundada. Estruture a resposta com tópicos claros, "
        "contexto completo, análise detalhada e conclusões objetivas."
    ),
    "Canvas": (
        "Atue em modo Canvas de escrita e programação. Entregue textos ou códigos bem "
        "organizados, completos, prontos para edição e sem rodeios desnecessários,"
        " independentemente do numero de tokens gastos."
    ),
    "Criar Imagens": (
        "O usuário selecionou 'Criar Imagens'. Como este endpoint responde em texto, "
        "ajude criando um prompt visual rico e detalhado pronto para geradores de imagem, "
        "explicando que a geração direta de arquivos de imagem ainda não está ativada."
    ),
    "APP": (
        "O usuário selecionou 'APP'. O objetivo alem de principal "
)
}


def get_gemini_client() -> genai.Client:
    """Inicializa o cliente Gemini usando a variável de ambiente GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("A variável de ambiente GEMINI_API_KEY não está configurada.")
    return genai.Client(api_key=api_key)


def build_contents(history: list, current_message: str) -> list[types.Content]:
    """Converte o histórico enviado pelo frontend para o formato Content do SDK google-genai."""
    contents: list[types.Content] = []

    if isinstance(history, list):
        # Mantém apenas as últimas mensagens para controlar o contexto
        for item in history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = item.get("text")
            if role in ("user", "model") and isinstance(text, str) and text.strip():
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=text.strip())],
                    )
                )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=current_message)],
        )
    )
    return contents


@app.route("/", methods=["GET"])
def index():
    """Serve a interface principal localizada em templates/index.html."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Endpoint simples para monitoramento da hospedagem."""
    return jsonify({"status": "ok"}), 200


@app.route("/api/chat", methods=["POST"])
def chat():
    """Recebe a mensagem, modelo, ferramenta e histórico do frontend e consulta o Gemini."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"erro": "Requisição inválida: envie um JSON válido."}), 400

    message = payload.get("message")
    if not isinstance(message, str):
        message = ""
    message = message.strip()

    attachments = payload.get("attachments") or []
    if not isinstance(attachments, list):
        attachments = []

    if not message and not attachments:
        return jsonify({"erro": "Envie uma mensagem ou anexo antes de continuar."}), 400

    if len(message) > MAX_PROMPT_CHARS:
        return jsonify({
            "erro": f"A mensagem excede o limite de {MAX_PROMPT_CHARS} caracteres."
        }), 400

    # Resolve o modelo escolhido no dropdown do frontend
    selected_model_label = str(payload.get("model") or "").strip()
    gemini_model = MODEL_MAP.get(selected_model_label, DEFAULT_MODEL)

    # Monta instrução de sistema conforme ferramenta selecionada (Deep Research, Canvas, etc.)
    active_tool = payload.get("tool")
    system_instruction = (
        "Você é um assistente de IA prestativo, claro e objetivo. Responda em português do Brasil "
        "salvo se o usuário pedir outro idioma, responda sempre com informação atualizada de acordo com o dia."
    )
    if isinstance(active_tool, str) and active_tool in TOOL_INSTRUCTIONS:
        system_instruction += f"\n\nModo ativo ({active_tool}): {TOOL_INSTRUCTIONS[active_tool]}"

    # Se houver nomes de anexos enviados, informa ao modelo no contexto textual
    final_user_prompt = message
    clean_names = [str(name) for name in attachments if isinstance(name, str) and name.strip()]
    if clean_names:
        anexos_txt = ", ".join(clean_names)
        final_user_prompt = (
            f"[Arquivos anexados pelo usuário: {anexos_txt}]\n{message}"
            if message
            else f"[Arquivos anexados pelo usuário: {anexos_txt}]"
        )

    history = payload.get("history") or []

    try:
        client = get_gemini_client()
        contents = build_contents(history, final_user_prompt)

        response = client.models.generate_content(
            model=gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                date=today,
            ),
        )

        reply_text = (response.text or "").strip()
        if not reply_text:
            return jsonify({"erro": "O Gemini não retornou texto para esta solicitação."}), 502

        return jsonify({
            "reply": reply_text,
            "model_used": gemini_model,
        }), 200

    except RuntimeError as exc:
        app.logger.error("Erro de configuração: %s", exc)
        return jsonify({"erro": "Chave GEMINI_API_KEY não configurada no servidor."}), 500

    except genai_errors.APIError as exc:
        status_code = getattr(exc, "code", 502) or 502
        app.logger.warning("Erro da API Gemini (%s): %s", status_code, exc)
        if status_code == 429:
            return jsonify({
                "erro": "Limite de requisições da API Gemini atingido. Aguarde alguns segundos e tente novamente."
            }), 429
        if status_code in (400, 401, 403):
            return jsonify({
                "erro": "Falha de autenticação ou permissão na API Gemini. Verifique sua GEMINI_API_KEY."
            }), 502
        return jsonify({"erro": "Erro ao comunicar com a API do Gemini."}), 502

    except Exception as exc:
        app.logger.exception("Erro inesperado em /api/chat: %s", exc)
        return jsonify({"erro": "Erro interno no servidor ao processar sua mensagem."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)