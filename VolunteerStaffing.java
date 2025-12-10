import java.io.File;
import java.io.FileNotFoundException;
import java.io.PrintWriter;
import java.util.*;

public class VolunteerStaffing {

    // Graph represented as an Adjacency Matrix 
    // capacity[u][v] stores the capacity of edge u -> v
    static int[][] capacity;
    static List<List<Integer>> adj; 
    
    public static void main(String[] args) {
        System.out.println("--- Running Specific Scenario ---");

        // 3 Volunteers, 2 Shifts
        // V1: Limit 2, avail for S1, S2
        // V2: Limit 1, avail for S1
        // V3: Limit 1, avail for S2
        // Shift 1 needs 2 people. Shift 2 needs 1 person. Total needed: 3.
        
        int numVolunteers = 3;
        int numShifts = 2;
        int source = 0;
        int sink = numVolunteers + numShifts + 1;
        int totalNodes = sink + 1;

        initGraph(totalNodes);

        // Edges: Source -> Volunteers (Cap: Limit)
        addEdge(source, 1, 2); // V1
        addEdge(source, 2, 1); // V2
        addEdge(source, 3, 1); // V3

        // Edges: Volunteers -> Shifts (Cap: 1)
        // Shift nodes are 4 (S1) and 5 (S2)
        addEdge(1, 4, 1); // V1 -> S1
        addEdge(1, 5, 1); // V1 -> S2
        addEdge(2, 4, 1); // V2 -> S1
        addEdge(3, 5, 1); // V3 -> S2

        // Edges: Shifts -> Sink (Cap: Demand)
        addEdge(4, sink, 2); // S1 needs 2
        addEdge(5, sink, 1); // S2 needs 1

        int totalDemand = 2 + 1;
        int maxFlow = edmondsKarp(source, sink, totalNodes);

        System.out.println("Max Flow: " + maxFlow);
        System.out.println("Total Demand: " + totalDemand);
        if(maxFlow == totalDemand) {
            System.out.println("SUCCESS: All shifts can be staffed.");
        } else {
            System.out.println("FAILURE: Cannot staff all shifts.");
        }

        System.out.println("\n--- Running Experimental Analysis ---");
        runExperiments();
    }

    // Initialize graph structures
    static void initGraph(int nodes) {
        capacity = new int[nodes][nodes];
        adj = new ArrayList<>();
        for (int i = 0; i < nodes; i++) adj.add(new ArrayList<>());
    }

    // Add directed edge
    static void addEdge(int u, int v, int cap) {
        adj.get(u).add(v);
        adj.get(v).add(u); // Add backward edge for residual graph reference
        capacity[u][v] = cap;
    }

    // Edmonds-Karp Algorithm for Max Flow
    static int edmondsKarp(int s, int t, int n) {
        int flow = 0;
        while (true) {
            int[] parent = new int[n];
            Arrays.fill(parent, -1);
            Queue<Integer> q = new LinkedList<>();
            q.offer(s);
            parent[s] = s;

            while (!q.isEmpty()) {
                int u = q.poll();
                if (u == t) break;
                for (int v : adj.get(u)) {
                    // If v is not visited and there is available capacity
                    if (parent[v] == -1 && capacity[u][v] > 0) {
                        parent[v] = u;
                        q.offer(v);
                    }
                }
            }

            // If sink not reached, no augmenting path
            if (parent[t] == -1) break;

            // Find bottleneck capacity along the path
            int pathFlow = Integer.MAX_VALUE;
            for (int v = t; v != s; v = parent[v]) {
                int u = parent[v];
                pathFlow = Math.min(pathFlow, capacity[u][v]);
            }

            // Update residual capacities
            for (int v = t; v != s; v = parent[v]) {
                int u = parent[v];
                capacity[u][v] -= pathFlow;
                capacity[v][u] += pathFlow;
            }

            flow += pathFlow;
        }
        return flow;
    }

    // Experimental Setup for Bonus Points
    static void runExperiments() {
        System.out.println("Running experiments and saving to results.csv...");
        
        // Use try-with-resources to automatically close the writer
        try (PrintWriter writer = new PrintWriter(new File("results.csv"))) {
            
            // Write CSV Header
            writer.println("Volunteers,Shifts,Time(ms)");
            
            // Test with increasing sizes
            int[] sizes = {50, 100, 200, 500, 1000, 1500, 2000}; 
            
            for(int size : sizes) {
                int v = size;      
                int s = size / 2;  
                
                // Build random graph
                int source = 0;
                int sink = v + s + 1;
                int totalNodes = sink + 1;
                initGraph(totalNodes);

                Random rand = new Random();
                
                // Random connections
                for(int i=1; i<=v; i++) {
                    addEdge(source, i, rand.nextInt(3) + 1); 
                    for(int k=0; k<3; k++) {
                        int shiftID = v + 1 + rand.nextInt(s);
                        if(capacity[i][shiftID] == 0) addEdge(i, shiftID, 1);
                    }
                }
                for(int j=1; j<=s; j++) {
                    addEdge(v+j, sink, rand.nextInt(5) + 1); 
                }

                // Measure Time
                long startTime = System.nanoTime();
                edmondsKarp(source, sink, totalNodes);
                long endTime = System.nanoTime();
                
                double durationMs = (endTime - startTime) / 1e6;
                
                // Write to CSV
                writer.printf("%d,%d,%.3f\n", v, s, durationMs);
                System.out.printf("Processed size %d in %.3f ms\n", v, durationMs);
            }
            
        } catch (FileNotFoundException e) {
            System.err.println("Error writing to CSV file: " + e.getMessage());
        }
    }
}