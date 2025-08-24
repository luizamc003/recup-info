# Em seu código principal
from personalized_empathy_generator import PersonalizedEmpathyGenerator

# Carrega o modelo treinado
generator = PersonalizedEmpathyGenerator("./modelo_empatia_personalizado")

# Gera respostas
texto_usuario = "Estou me sentindo muito ansioso e não consigo dormir"
resposta = generator.generate_response(texto_usuario)
print(resposta)