# Sistema de Estoque e Vendas

Aplicação web para gestão de estoque e vendas de uma rede de lojas, com dashboard interativo para acompanhamento de indicadores e módulo de sugestão de reposição de produtos baseado em machine learning. Desenvolvida em Python, utilizando Streamlit e PostgreSQL.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-336791?logo=postgresql&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

![Fluxograma do sistema](fluxo_sistema.png)

## Sumário

- [Visão geral](#visão-geral)
- [Demonstração online](#demonstração-online)
- [Funcionalidades](#funcionalidades)
- [Fluxo de funcionamento](#fluxo-de-funcionamento)
- [Tecnologias](#tecnologias)
- [Modelo de dados](#modelo-de-dados)
- [Reposição sugerida](#reposição-sugerida)
- [Execução](#execução)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Autor](#autor)

## Visão geral

O sistema acompanha o estoque e as vendas de **5 lojas** e **20 produtos**, mantendo uma linha por dia, loja e produto em uma tabela PostgreSQL. A cada dia, o app cria automaticamente os registros do dia a partir do último estoque conhecido; as entradas de estoque e as vendas são lançadas pela barra lateral e refletidas no dashboard.

Com base no histórico de vendas, um modelo Random Forest prevê a demanda dos próximos dias e gera sugestões de reposição de produtos para cada loja, considerando a necessidade de estoque.

## Demonstração online

**[Acesse o app no Streamlit](COLE-AQUI-O-LINK-DO-APP)**

> [!NOTE]
> Na versão pública, os botões **ADICIONAR AO ESTOQUE** e **REGISTRAR VENDA** da barra lateral estão **desativados**, para que nenhum visitante altere a base de dados. O restante do aplicativo pode ser explorado normalmente: filtros, dashboard e sugestões de reposição. O código dessas operações permanece no repositório, comentado. A **atualização diária automática** também está desativada: sem vendas registradas, os dias novos entrariam com venda zero e distorceriam as sugestões de reposição. Por isso, os dados exibidos são um recorte fixo do histórico. O restante do aplicativo pode ser explorado normalmente: filtros, dashboard e sugestões de reposição. O código dessas operações permanece no repositório, comentado.

## Funcionalidades

- **Atualização diária automática:** ao abrir o app, cria as linhas do dia copiando o último estoque e estimando a demanda pela média dos 3 últimos dias. A rotina não duplica registros se o dia já foi atualizado. *(Desativada na demonstração online.)*
- **Adicionar estoque:** formulário na barra lateral que soma a quantidade ao nível de estoque do dia. *(Desativado na demonstração online.)*
- **Registrar venda:** valida se há estoque disponível, atualiza as unidades vendidas e o estoque, e armazena preço, desconto, clima e preço da concorrência. *(Desativado na demonstração online.)*
- **Dashboard interativo por loja**, com filtros de produtos e período:
  - KPIs de faturamento total e unidades vendidas;
  - nível de estoque por produto;
  - faturamento diário e acumulado;
  - ranking top 10 de vendas;
  - mapa de calor de vendas por dia e mês;
  - desempenho por estação do ano (sazonalidade).
- **Reposição sugerida:** painel com a quantidade a repor por loja e produto.

## Fluxo de funcionamento

1. **Atualização diária:** ao abrir o app, cria as linhas do dia no banco. Na demonstração online, essa etapa está desativada.
2. **Entradas:** o usuário adiciona estoque ou registra vendas; cada operação atualiza a linha do dia e limpa o cache. Na demonstração online, essas operações estão desativadas.
3. **Banco de dados:** a tabela `estoque_vendas` concentra todo o histórico.
4. **Carregamento do histórico:** dias fechados ficam em cache por 24 h e o dia atual por 30 s.
5. **Filtros:** loja, produtos e período recortam os dados e redesenham o painel.
6. **Dashboard:** exibe os indicadores e gráficos.
7. **Reposição sugerida:** a partir do botão do dashboard, o modelo é executado e as sugestões são exibidas em uma janela.

## Tecnologias

| Tecnologia | Uso no projeto |
|---|---|
| Python | Linguagem de todo o aplicativo |
| Streamlit | Interface web, formulários, filtros e cache |
| PostgreSQL | Armazenamento do histórico de estoque e vendas |
| Plotly | Gráficos interativos do dashboard |
| scikit-learn | Modelo Random Forest para previsão de demanda |

O banco PostgreSQL é hospedado no [Supabase](https://supabase.com) e acessado pela biblioteca `supabase-py`.

## Modelo de dados

Tabela `estoque_vendas`, com uma linha por dia, loja (`S001` a `S005`) e produto (`P0001` a `P0020`):

![Tabela estoque_vendas no banco de dados](database.png)

| Coluna | Descrição |
|---|---|
| `data` | Data do registro |
| `id_loja` | Identificador da loja |
| `id_produto` | Identificador do produto |
| `categoria` | Categoria do produto |
| `regiao` | Região da loja |
| `nivel_estoque` | Unidades em estoque |
| `unidades_vendidas` | Unidades vendidas no dia |
| `preco` | Preço unitário praticado |
| `desconto` | Desconto aplicado (%) |
| `condicao_climatica` | Condição do clima no dia |
| `promocao` | Indicador de promoção |
| `preco_concorrente` | Preço praticado pela concorrência |
| `sazonalidade` | Estação do ano |
| `demanda` | Demanda do dia (na atualização diária, média dos 3 últimos dias) |

O conjunto de dados utilizado foi adaptado a partir do dataset [Retail Store Inventory and Demand Forecasting](https://www.kaggle.com/datasets/atomicd/retail-store-inventory-and-demand-forecasting), disponibilizado no Kaggle.


## Reposição sugerida

A previsão usa um **Random Forest Regressor** em um pipeline do scikit-learn (imputação pela mediana e one-hot encoding), treinado com os **últimos 90 dias** de histórico.

- A previsão é **recursiva** para um horizonte de **4 dias** (prazo de abastecimento de 1 dia + cobertura de 3 dias).
- Cada produto recebe um **estoque-alvo**, que soma a demanda prevista a uma margem de segurança calculada a partir do erro do modelo em uma validação temporal de 21 dias.
- A **quantidade sugerida** é a diferença entre o estoque-alvo e o estoque atual. Produtos acima do alvo não entram na lista de reposição.

## Execução

O app depende de um banco PostgreSQL próprio (por exemplo, no Supabase) com a tabela `estoque_vendas`. As credenciais ficam em `st.secrets` e **nunca** são versionadas.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Estrutura do projeto

```
.
├── app.py             # Arquivo de inicialização da aplicação
├── config.py          # Constantes e configurações
├── banco.py           # Conexão com o banco de dados PostgreSQL
├── historico.py       # Carregamento, cache e filtros do histórico
├── graficos.py        # KPIs e gráficos do dashboard
├── modelo.py          # Cálculo da reposição sugerida
├── estilo.py          # CSS do aplicativo
├── logo.png           # Logo exibida na barra lateral
├── fluxo_sistema.png  # Fluxograma do funcionamento da aplicação web
├── requirements.txt   # Dependências
└── README.md
```

## Autor

**Carlos Filho**
Engenheiro Químico e Analista de Dados

- LinkedIn: https://www.linkedin.com/in/carlos-filho-5a0a1a1a7
- GitHub: https://github.com/CarlosFFilho
