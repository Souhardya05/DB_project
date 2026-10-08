import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
uri, user, pwd = os.getenv("NEO4J_URI"), os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")
print("Using:", uri, user, "pwd loaded:", bool(pwd))

driver = GraphDatabase.driver(uri, auth=(user, pwd))
driver.verify_connectivity()
print("✅ Neo4j auth OK")
driver.close()