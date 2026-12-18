# Composite frontend integration

Analysis Studio submits an explicit targetless composition through the existing run endpoint. The server supplies its current resource limits when the request omits them. Run status exposes the bounded composition provenance for stage monitoring and Results.

The composite visualization endpoint reads the referenced reduction and clustering results, compares their saved row mappings, and returns at most 2,000 aligned points. The frontend requests 1,500 points and checks both result identifiers before displaying cluster colors. It never downloads a full matrix for the chart.

Playground discovers composite stages through the existing artifact list, then resolves the selected run through the composite model endpoint. Prediction uses the saved input schema. The form holds at most 20 rows in memory and clears them after a successful submission. The server remains authoritative.

The prediction request schema permits up to 1,000 rows. The inference service checks its estimated request and workspace memory against the smaller of the saved budget and 128 MiB. These checks occur after FastAPI parses the request body. The application entry point has no configurable pre-parsing body-size limit. An upstream proxy may impose its own limit, depending on deployment. No additional middleware is installed here.

Memory estimates are conservative and do not measure process peak usage. NMF processes a request together to preserve its iterative transform behavior. Independent ownership and filesystem security verification remains outstanding and was not performed in this phase.
