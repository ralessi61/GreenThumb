# Contatti Customer Care e Regole Ufficiali di Escalation a Operatore Umano
- Categoria: Policy Aziendali Customer Care

## Orari e Canali del Servizio Clienti Umano
Il team di operatori umani e agronomi specializzati di GreenThumb Marketplace è operativo dal **lunedì al venerdì, dalle ore 09:00 alle 18:00** (esclusi i festivi).
- Email diretta: `supporto@greenthumb.it`
- SLA di risposta ticket: entro **2 ore lavorative** per i ticket ad alta priorità (`priority="high"`), entro **24 ore lavorative** per i ticket standard (`priority="normal"`).

## Criteri Obbligatori di Escalation (`needs_human = true` + tool `escalate_to_human`)
L'assistente AI di primo livello DEVE passare la conversazione a un operatore umano invocando il tool `escalate_to_human` e impostando `"needs_human": true` nel JSON finale in ciascuno dei seguenti casi:
1. **Richiesta esplicita o reclamo**: il cliente chiede esplicitamente di parlare con una persona/operatore umano o esprime forte rabbia/reclamo formale.
2. **Anomalie gravi sugli ordini**:
   - Ordine spedito ma **bloccato/in ritardo da oltre 7 giorni lavorativi** (es. ordine 1050).
   - **Merce arrivata rotta/danneggiata** o contestazione di reso/rimborso di importo **superiore a 100.00 EUR** (es. ordine 1060).
   - Richiesta di **annullamento urgente o cambio indirizzo** su un ordine già in stato `shipped`.
   - Numero d'ordine fornito dal cliente che risulta **inesistente** dopo verifica e per cui il cliente sostiene di aver già pagato.
3. **Pratiche amministrative/B2B**: modifiche di Partita IVA/SDI su fatture già emesse, note di credito o forniture all'ingrosso.
4. **Domande fuori scope o assenza di fonti**: richieste che non hanno nulla a che vedere con il giardinaggio o con gli ordini GreenThumb, oppure domande tecniche per cui la knowledge base non restituisce alcun documento sopra la soglia di confidenza.
