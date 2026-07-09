# pip install transformers torch
# pip install fastapi uvicorn

# biblioteca para a API
from fastapi import FastAPI, HTTPException
# biblioteca para definir estrutura e regras de validação dos dados recebidos
from pydantic import BaseModel
# biblioteca para o modelo
from transformers import pipeline

# O que está antes do @app é executado apenas uma vez ao rodar "python api_bullying.py"
app = FastAPI(title="API: Detecção de Bullying - TCC")

path_modelo = "./modelo_bullying_detectado"
classificador = pipeline(task='text-classification', model=path_modelo, tokenizer=path_modelo)

# RequisitarTexto herda de BaseModel
class RequisitarTexto(BaseModel):
    texto:str

@app.post("/analisar")
def analisar_texto(dados:RequisitarTexto):
    if not dados.texto.strip():
        # String vazia
        raise HTTPException(status_code=400, detail="Não é permitido enviar strings vazias.")
    
    try:
        resultado = classificador(dados.texto)[0]
        return {
            "frase_analisada" : dados.texto,
            "classe" : resultado['label'],
            "certeza" : round(resultado['score'],4) 
        }
    except Exception as e:
        # Tratamento de erro de compilação
        raise HTTPException(status_code=500, detail="Ocorreu um erro na classificação do texto.")
    
# executar apenas se o script for chamado diretamente
if __name__ == "__main__":
    import uvicorn
    # definir porta e host
    # 0.0.0.0 aceita qualquer um
    uvicorn.run(app, host="0.0.0.0", port=8000)

# Como testar?
# python api_bullying.py -> no terminal
# http://127.0.0.1:8000/docs para acessar a API
