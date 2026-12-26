-- Prints every answer of one-argument predicates: a line "<key> <A1> <A1> ..."
-- for each key on the command line. After an answer the driver backtracks into
-- the machine, so no aggregate takes part. Prints `more` after 20 answers.
module Main where

import qualified Data.Map.Strict as Map
import qualified Data.IntMap.Strict as IM
import Data.Array (listArray)
import System.Environment (getArgs)
import WamTypes
import WamRuntime
import Predicates
import qualified Lowered

main :: IO ()
main = getArgs >>= mapM_ (\key -> putStrLn (unwords (key : answers key)))

answers :: String -> [String]
answers key = case Map.lookup key allLabels of
    Nothing -> ["undefined"]
    Just pc -> limit (collect (run ctx (start pc)))
  where
    limit xs = take 20 xs ++ ["more" | not (null (drop 20 xs))]
    collect Nothing  = []
    collect (Just s) = display (derefVar (wsBindings s) (Unbound 0)) : collect (backtrack s >>= run ctx)
    display (Integer n) = show n
    display v = show v
    start pc = emptyState
      { wsPC = pc, wsRegs = IM.fromList [(1, Unbound 0)], wsVarCounter = 1, wsCP = 0 }

ctx :: WamContext
ctx = WamContext
  { wcCode = listArray (1, length allCode) allCode
  , wcLabels = allLabels
  , wcForeignFacts = Map.empty
  , wcForeignConfig = Map.empty
  , wcLoweredPredicates = Lowered.loweredPredicates
  , wcInternTable = compileTimeAtomTable
  , wcFfiFacts = Map.empty
  , wcFfiWeightedFacts = Map.empty
  , wcInlineFacts = Map.empty
  , wcFactSources = Map.empty
  , wcEdgeLookups = Map.empty
  }
