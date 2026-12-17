import Combine
import CoreLocation
import MapKit
import SwiftUI

// In-memory selection. A separate, explicit USB check can sample this polyline.
struct RoutePlan {
    let destination: MKMapItem
    let options: [MKRoute]
    var index = 0
    var route: MKRoute { options[index] }

    var summary: String {
        let distance = Measurement(value: route.distance, unit: UnitLength.meters)
            .formatted(.measurement(width: .abbreviated, usage: .road))
        let via = route.name.isEmpty ? "" : " via \(route.name)"
        return "\(Int(ceil(route.expectedTravelTime / 60))) min · \(distance)\(via)"
    }

    var overview: MapCameraPosition {
        Self.overview(for: route.polyline)
    }

    static func overview(for line: MKPolyline) -> MapCameraPosition {
        let bounds = line.boundingMapRect
        let margin = max(bounds.width, bounds.height) * 0.30
        return .rect(bounds.insetBy(dx: -margin, dy: -margin))
    }
}

// The live plan is a display-only OSM line from the Mac. Apple route
// options remain local to the picker, including its steps and ETA.
struct LiveRouteUpdate: Decodable {
    let request: Int
    let points: [[Double]]
    let rerouted: Bool

    var polyline: MKPolyline? {
        guard (2...2048).contains(points.count) else { return nil }
        var coordinates = [CLLocationCoordinate2D]()
        for point in points {
            guard point.count == 2 else { return nil }
            let coordinate = CLLocationCoordinate2D(latitude: point[1], longitude: point[0])
            guard CLLocationCoordinate2DIsValid(coordinate) else { return nil }
            coordinates.append(coordinate)
        }
        return MKPolyline(coordinates: coordinates, count: coordinates.count)
    }
}

// A bounded sample fits in one newline-delimited USB message, even for a long
// trip. Index by original vertex so the Mac can check order and both endpoints.
struct RouteSample: Encodable {
    struct Vertex: Encodable {
        let index: Int
        let latitude: Double
        let longitude: Double
    }

    let type = "route_sample"
    let version = 1
    let total: Int
    let points: [Vertex]

    init(_ polyline: MKPolyline?) {
        let count = polyline?.pointCount ?? 0
        total = count
        guard let polyline, count >= 2 else {
            points = []
            return
        }
        let size = min(count, 128)
        let vertices = polyline.points()
        points = (0..<size).map { i in
            let index = i * (count - 1) / (size - 1)
            let coord = vertices[index].coordinate
            return Vertex(index: index, latitude: coord.latitude, longitude: coord.longitude)
        }
    }
}

@MainActor
enum AppleRouting {
    static func search(_ text: String, near location: CLLocation?) async throws -> [MKMapItem] {
        let request = MKLocalSearch.Request()
        request.naturalLanguageQuery = text
        if let location {
            request.region = MKCoordinateRegion(
                center: location.coordinate,
                latitudinalMeters: 50000, longitudinalMeters: 50000)
        }
        let response = try await MKLocalSearch(request: request).start()
        return Array(response.mapItems.prefix(8))
    }

    static func drivingRoutes(from location: CLLocation, to place: MKMapItem) async throws -> RoutePlan? {
        let request = MKDirections.Request()
        if #available(iOS 26, *) {
            request.source = MKMapItem(location: location, address: nil)
        } else {
            request.source = MKMapItem(placemark: MKPlacemark(coordinate: location.coordinate))
        }
        request.destination = place
        request.transportType = .automobile
        request.requestsAlternateRoutes = true
        let routes = try await MKDirections(request: request).calculate().routes
        guard !routes.isEmpty else { return nil }
        return RoutePlan(destination: place, options: routes)
    }

    static func address(_ place: MKMapItem) -> String {
        if #available(iOS 26, *) { return place.address?.fullAddress ?? "" }
        return place.placemark.title ?? ""
    }
}

// Keep the origin current while the sheet is open, even before a Mac connects.
// This manager is independent of the recorder's location stream.
@MainActor
private final class RouteOrigin: NSObject, ObservableObject, @preconcurrency CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    @Published private(set) var location: CLLocation?
    @Published private(set) var error: String?
    private var requested = false

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.distanceFilter = 10
    }

    func refresh() {
        requested = true
        error = nil
        location = nil
        locationManagerDidChangeAuthorization(manager)
    }

    func stop() {
        requested = false
        manager.stopUpdatingLocation()
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard requested else { return }
        switch manager.authorizationStatus {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse, .authorizedAlways:
            manager.startUpdatingLocation()
        default:
            error = "Allow location access in Settings to plan from here."
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let fix = locations.last, fix.horizontalAccuracy >= 0,
            abs(fix.timestamp.timeIntervalSinceNow) < 60
        else {
            error = "Couldn’t find your current location."
            return
        }
        error = nil
        location = fix
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        self.error = "Couldn’t find your current location. Try again."
    }
}

// Shown alongside the streaming controls. Opening the planner edits a copy,
// so cancelling a search leaves the previously selected route intact.
struct RouteSection: View {
    @Binding var selection: RoutePlan?
    @Binding var showingPlanner: Bool
    var liveRoute: MKPolyline? = nil

    var body: some View {
        Section("Planned route") {
            if let selection {
                let line = liveRoute ?? selection.route.polyline
                Map(initialPosition: RoutePlan.overview(for: line), interactionModes: []) {
                    UserAnnotation()
                    Marker(item: selection.destination)
                    MapPolyline(line).stroke(.blue, lineWidth: 5)
                }
                .id(ObjectIdentifier(line))
                .frame(height: 165)
                .listRowInsets(EdgeInsets())
                VStack(alignment: .leading, spacing: 4) {
                    Text(selection.destination.name ?? "Destination").font(.headline)
                    Text(
                        liveRoute == nil ? selection.summary : "Live Mac route · © OpenStreetMap contributors"
                    )
                    .font(.subheadline).foregroundStyle(.secondary)
                }
            }
            Button {
                showingPlanner = true
            } label: {
                Label(selection == nil ? "Plan a route" : "View or change route", systemImage: "map")
            }
            if selection != nil {
                Button("Clear route", role: .destructive) { selection = nil }
            }
        }
    }
}

struct RoutePlanner: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.verticalSizeClass) private var heightClass
    @StateObject private var origin = RouteOrigin()
    @State private var query = ""
    @State private var places: [MKMapItem] = []
    @State private var plan: RoutePlan?
    @State private var camera: MapCameraPosition = .automatic
    @State private var request: Task<Void, Never>?
    @State private var message: String?
    @FocusState private var editing: Bool
    private let select: (RoutePlan) -> Void

    init(initial: RoutePlan?, select: @escaping (RoutePlan) -> Void) {
        _plan = State(initialValue: initial)
        self.select = select
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                HStack {
                    TextField("Address or place", text: $query)
                        .textFieldStyle(.roundedBorder)
                        .focused($editing)
                        .submitLabel(.search)
                        .onSubmit { search() }
                    Button("Search") { search() }
                        .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                .disabled(request != nil)
                .padding(.horizontal)

                let layout = heightClass == .compact ? AnyLayout(HStackLayout()) : AnyLayout(VStackLayout())
                layout {
                    if let plan {
                        Map(initialPosition: plan.overview) {
                            UserAnnotation()
                            Marker(item: plan.destination)
                            MapPolyline(plan.route.polyline).stroke(.blue, lineWidth: 5)
                        }
                        .id(ObjectIdentifier(plan.route))
                        .mapControls { MapUserLocationButton() }
                        .frame(minHeight: 140)
                        .onTapGesture { editing = false }
                    } else {
                        Map(position: $camera) {
                            UserAnnotation()
                            ForEach(places.indices, id: \.self) { index in
                                Marker(item: places[index])
                            }
                        }
                        .mapControls { MapUserLocationButton() }
                        .frame(minHeight: 140)
                        .onTapGesture { editing = false }
                    }

                    VStack(spacing: 6) {
                        if let error = origin.error {
                            Text(error).font(.footnote).padding(.horizontal)
                            Button("Retry location") { origin.refresh() }
                        } else if origin.location == nil {
                            ProgressView("Finding your location…")
                        }
                        if request != nil { ProgressView() }
                        if let message { Text(message).font(.subheadline).padding(.horizontal) }
                        if let plan, !editing {
                            details(plan)
                        } else if !places.isEmpty {
                            List(places.indices, id: \.self) { index in
                                let place = places[index]
                                Button {
                                    directions(to: place)
                                } label: {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(place.name ?? "Destination")
                                        Text(AppleRouting.address(place)).font(.caption).foregroundStyle(
                                            .secondary)
                                    }
                                }
                                .disabled(request != nil || origin.location == nil)
                            }
                            .listStyle(.plain)
                        }
                    }
                }
            }
            .navigationTitle("Plan a route")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
            .onAppear {
                origin.refresh()
                if plan == nil { camera = .userLocation(fallback: .automatic) }
            }
            .onDisappear {
                request?.cancel()
                origin.stop()
            }
        }
    }

    @ViewBuilder
    private func details(_ preview: RoutePlan) -> some View {
        VStack(spacing: 6) {
            if preview.options.count > 1 {
                Picker(
                    "Route",
                    selection: Binding(
                        get: { preview.index },
                        set: { index in
                            plan?.index = index
                        })
                ) {
                    ForEach(preview.options.indices, id: \.self) { index in
                        Text("Route \(index + 1)").tag(index)
                    }
                }
                .pickerStyle(.segmented)
            }
            Text(preview.destination.name ?? "Destination").font(.headline).lineLimit(1)
            Text(preview.summary).font(.subheadline).lineLimit(2)
            Button("Use this route") {
                select(preview)
                dismiss()
            }
            .buttonStyle(.borderedProminent)
            Text("Live USB preview sends only the destination. The Mac’s route may differ.")
                .font(.caption).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Button("Recalculate from here") { directions(to: preview.destination) }
                .font(.subheadline)
                .disabled(origin.location == nil)
        }
        .disabled(request != nil)
        .padding(.horizontal)
        List(preview.route.steps.indices, id: \.self) { index in
            let step = preview.route.steps[index]
            if !step.instructions.isEmpty {
                Text(step.instructions)
            }
        }
        .listStyle(.plain)
    }

    private func search() {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, request == nil else { return }
        editing = false
        message = nil
        places = []
        plan = nil
        request = Task {
            defer { request = nil }
            do {
                let results = try await AppleRouting.search(text, near: origin.location)
                try Task.checkCancellation()
                places = results
                if results.isEmpty { message = "No matches. Try adding a city." }
                camera = .automatic
            } catch {
                if !Task.isCancelled { message = error.localizedDescription }
            }
        }
    }

    private func directions(to destination: MKMapItem) {
        guard let location = origin.location, request == nil else { return }
        editing = false
        message = nil
        request = Task {
            defer { request = nil }
            do {
                let result = try await AppleRouting.drivingRoutes(from: location, to: destination)
                try Task.checkCancellation()
                guard let result else {
                    message = "No driving route found. Try another destination."
                    return
                }
                plan = result
                places = []
            } catch {
                if !Task.isCancelled { message = error.localizedDescription }
            }
        }
    }
}
