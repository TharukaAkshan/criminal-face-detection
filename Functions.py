from sqlalchemy import  create_engine
import urllib
import pandas as pd


def alchemy_connection(driver, server, database, username, password):
    
    # convert userpassword
    pwd = urllib.parse.quote_plus(password)

    #SQL Alchemy Connection
    engine = create_engine(f"mssql+pyodbc://{username}:{pwd}@{server}/{database}?driver={driver}")
    
    return engine



def CheckDatabase(username, password , engine):
    result : bool
    query = """
        select * from [RegisterTest] where Username = '{}' and Password ='{}'
        """.format(username, password)
         
    result = pd.read_sql_query(query, engine)
    
    if result.empty:
        return False
    else:
        return True
    
    
def GetCriminalData(index, engine):

    query = """
        select * from [CriminalData] where ArrestNo = '{}'
        """.format(index)
         
    result = pd.read_sql_query(query, engine)
    
    resultdf = pd.DataFrame(result)
    
    return resultdf
