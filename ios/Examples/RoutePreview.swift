// Standalone MapKit example. The Carthing GPS app uses RoutePlanner instead.
// To try this view, add it to a SwiftUI target with When In Use location access.
// Present it inside a NavigationStack with NavigationLink("Preview a route") { RoutePreview() }.
import MapKit
import SwiftUI

struct RoutePreview: View {
    @State private var query = ""
    @State private var places: [MKMapItem] = []
    @State private var destination: MKMapItem?
    @State private var routes: [MKRoute] = []
    @State private var selected = 0
    @State private var camera: MapCameraPosition = .userLocation(fallback: .automatic)
    @State private var busy = false
    @State private var message: String?

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                TextField("Address or place", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .submitLabel(.search)
                    .onSubmit { search() }
                Button("Search") { search() }
                    .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .disabled(busy)
            .padding(.horizontal)

            Map(position: $camera) {
                UserAnnotation()
                if let destination {
                    Marker(item: destination)
                } else {
                    ForEach(places.indices, id: \.self) { index in
                        Marker(item: places[index])
                    }
                }
                if routes.indices.contains(selected) {
                    MapPolyline(routes[selected].polyline)
                        .stroke(.blue, lineWidth: 5)
                }
            }
            .mapControls { MapUserLocationButton() }
            .frame(minHeight: 170)

            if busy { ProgressView() }
            if let message { Text(message).padding(.horizontal) }
            if !places.isEmpty {
                List(places.indices, id: \.self) { index in
                    let place = places[index]
                    Button {
                        directions(to: place)
                    } label: {
                        VStack(alignment: .leading) {
                            Text(place.name ?? "Destination")
                            Text(address(place)).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .listStyle(.plain)
            } else if routes.indices.contains(selected) {
                let route = routes[selected]
                Picker("Route", selection: $selected) {
                    ForEach(routes.indices, id: \.self) { index in
                        Text("Route \(index + 1)").tag(index)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .onChange(of: selected) { _, _ in camera = .automatic }
                Text("\(route.name) · \(Int(ceil(route.expectedTravelTime / 60))) min")
                    .font(.headline)
                List(route.steps.indices, id: \.self) { index in
                    let step = route.steps[index]
                    if !step.instructions.isEmpty { Text(step.instructions) }
                }
                .listStyle(.plain)
            }
        }
        .navigationTitle("Route preview")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func address(_ place: MKMapItem) -> String {
        if #available(iOS 26, *) { return place.address?.fullAddress ?? "" }
        return place.placemark.title ?? ""
    }

    private func search() {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !busy else { return }
        let request = MKLocalSearch.Request()
        request.naturalLanguageQuery = text
        busy = true
        destination = nil
        places = []
        routes = []
        selected = 0
        message = nil
        Task {
            defer { busy = false }
            do {
                let response = try await MKLocalSearch(request: request).start()
                places = Array(response.mapItems.prefix(8))
                if places.isEmpty { message = "No matches. Try including a city." }
                camera = .automatic
            } catch {
                message = error.localizedDescription
            }
        }
    }

    private func directions(to place: MKMapItem) {
        guard !busy else { return }
        let request = MKDirections.Request()
        request.source = .forCurrentLocation()
        request.destination = place
        request.transportType = .automobile
        request.requestsAlternateRoutes = true
        busy = true
        destination = place
        places = []
        message = nil
        Task {
            defer { busy = false }
            do {
                routes = try await MKDirections(request: request).calculate().routes
                if routes.isEmpty { message = "No driving route found." }
                camera = .automatic
            } catch {
                message = error.localizedDescription
            }
        }
    }
}
